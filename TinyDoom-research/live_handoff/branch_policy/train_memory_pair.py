"""Train a matched four-frame/continuous pair at each fixed seed, CPU only."""
import argparse
import asyncio
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import qualia
import torch
from torch.nn import functional as F
from tqdm import tqdm

from calibrate_memory_cpu import CHUNK, load_examples, step_logits
from collect_memory_corpus import CORPUS
from dry_run_memory_harness import chunk_plan
from smoke_memory_training import DEFAULT, ROOT, MemoryPolicy, hash_bytes, hash_file, write_json

OUT = DEFAULT.with_name('live-policy-memory-paired-v1')
ARMS = ('four', 'continuous')
LR = 0.001


def state_hash(model):
    return hash_bytes(b''.join(p.detach().numpy().tobytes() for p in model.parameters()))


def save_model(path, model):
    temporary = path.with_suffix('.tmp')
    torch.save(model.state_dict(), temporary)
    os.replace(temporary, path)


def run_pass(model, optimizer, samples, order, arm):
    loss_total = 0.0
    updates, labels, grad_peak, correct = 0, 0, 0.0, 0
    for index in tqdm(order, desc='Chronological episodes', leave=False):
        _, rgb, target, takeover = samples[index]
        state = None
        for block in chunk_plan(len(rgb), takeover, CHUNK, 0):
            a, b, t = block.start, block.stop, block.target_start
            if block.update is None:
                if arm == 'continuous':
                    with torch.no_grad():
                        _, state = model(rgb[a:b].unsqueeze(0), state)
                continue
            optimizer.zero_grad(set_to_none=True)
            logits, state = step_logits(model, rgb, a, b, t, state, arm)
            y = target[t-takeover:b-takeover]
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss; previous pass retained')
            loss.backward()
            norm = torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in model.parameters()]))
            if not torch.isfinite(norm):
                raise FloatingPointError('Non-finite gradient; previous pass retained')
            optimizer.step()
            grad_peak = max(grad_peak, float(norm))
            loss_total += float(loss.detach()) * len(y)
            correct += int((logits.detach().argmax(dim=-1) == y).sum())
            updates += 1
            labels += len(y)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError('Non-finite weights; previous pass retained')
    return updates, labels, loss_total/labels, correct/labels, grad_peak


def validate_reload(path, model, example, arm):
    restored = MemoryPolicy()
    restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    assert state_hash(restored) == state_hash(model)
    _, rgb, target, a = example
    b = a + min(8, len(target))
    with torch.no_grad():
        expected, _ = step_logits(model, rgb, a, b, a, None, arm)
        actual, _ = step_logits(restored, rgb, a, b, a, None, arm)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


async def main(output, smoke):
    torch.set_num_threads(1)
    started = perf_counter()
    source = json.loads((DEFAULT/'freeze.json').read_text())
    records = json.loads((CORPUS/'collection.json').read_text())
    assert [r['seed'] for r in records] == [r[0] for r in source['training_schedule']]
    train = [r for r in records if r['status'] == 'usable']
    train = train[:2] if smoke else train
    seeds, passes = ([0], 1) if smoke else (source['training_init_seeds'], 5)
    setups = {seed: np.random.default_rng(seed) for seed in seeds}
    orders = {str(seed): [rng.permutation(len(train)).tolist() for _ in range(passes)] for seed,rng in setups.items()}
    output.mkdir(parents=True, exist_ok=False)
    frozen = dict(smoke=smoke, device='cpu', threads=1, passes=passes, seeds=seeds, arms=ARMS,
                  chunk=CHUNK, optimizer='Adam', learning_rate=LR, checkpoint='final pass only',
                  episode_seeds=[row['seed'] for row in train], order_indices=orders,
                  source_freeze_sha256=hash_file(DEFAULT/'freeze.json'),
                  collection_sha256=hash_file(CORPUS/'collection.json'),
                  source_sha256={str(p.relative_to(ROOT)):hash_file(p) for p in (
                      Path(__file__).resolve(), Path(__file__).resolve().with_name('memory_policy.py'),
                      Path(__file__).resolve().with_name('calibrate_memory_cpu.py'),
                      Path(__file__).resolve().with_name('dry_run_memory_harness.py'))})
    write_json(output/'training-freeze.json', frozen)
    samples = load_examples(tqdm(train, desc='Loading verified training archives'))
    manifest = []
    history = []
    table = None if smoke else qualia.table('tinydoom-memory-training-v1', title='Matched history training by pass')
    for seed in seeds:
        expected_initial = None
        for arm in ARMS:
            torch.manual_seed(seed)
            model = MemoryPolicy()
            initial = state_hash(model)
            expected_initial = expected_initial or initial
            assert initial == expected_initial
            optimizer = torch.optim.Adam(model.parameters(), lr=LR)
            previous = output/f'{arm}-{seed}-latest.pt'
            cumulative = 0
            for epoch, order in enumerate(orders[str(seed)], 1):
                start = perf_counter()
                updates, labels, loss, accuracy, grad_peak = run_pass(model, optimizer, samples, order, arm)
                elapsed = perf_counter() - start
                assert labels == sum(r['teacher_labels'] for r in train)
                cumulative += updates
                row = dict(arm=arm, seed=seed, completed_pass=epoch, cumulative_updates=cumulative,
                           labels_this_pass=labels, train_cross_entropy=loss, train_label_accuracy=accuracy,
                           peak_grad_l2=grad_peak, pass_seconds=elapsed, labels_per_second=labels/elapsed)
                print(row, flush=True)
                save_model(previous, model)
                history.append(row)
                write_json(output/'training-history.json', history)
                if table is not None:
                    await table.write([row])
            path = output/f'{arm}-{seed}-final.pt'
            os.replace(previous, path)
            validate_reload(path, model, samples[0], arm)
            manifest.append(dict(arm=arm, seed=seed, path=path.name, sha256=hash_file(path),
                                 initialization_sha256=initial, updates=cumulative))
        matching = manifest[-2:]
        assert matching[0]['updates'] == matching[1]['updates']
    result = dict(training_plan_sha256=hash_file(output/'training-freeze.json'), checkpoints=manifest,
                  wall_seconds=perf_counter()-started)
    write_json(output/'final-checkpoints.json', result)
    if table is not None:
        print(await table.flush(), flush=True)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    output = args.output or (OUT.with_name(OUT.name+'-smoke') if args.smoke else OUT)
    asyncio.run(main(output.resolve(), args.smoke))
