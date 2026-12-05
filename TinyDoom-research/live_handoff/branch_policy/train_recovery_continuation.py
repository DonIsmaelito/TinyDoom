"""Train the two locked recovery continuations and freeze final weights before scoring."""
import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import qualia
import torch
from torch.nn.functional import cross_entropy
from tqdm import tqdm

from collect_recovery_continuation import COLLECTION, DEVELOPMENT, PROTOCOL
from confirm_pixel_policy import save, sha
from pixel_policy import load_cpu
from probe_stall_recovery import BENCHMARK, CHECKPOINT, HERE, ROOT, provenance
from recovery_batches import (BATCH, LR, MANIFEST, OPT_SEED, RECOVERY_SLOTS, ROUTE_SEEDS,
                              SHARED, UPDATES, load_recovery, load_route, make_batch, matched_indices)
from verify_recovery_continuation import read_json

ARMS = {'route_only': False, 'recovery': True}


def preflight(prep, route, recovery, schedule):
    meta = read_json(prep / 'provenance.json')
    expected = provenance(COLLECTION)
    expected['schedule'] = [list(row) for row in COLLECTION]
    assert all(meta[k] == v for k, v in expected.items()) and meta['smoke_only'] is False
    assert meta['collector_sha256'] == sha(HERE / 'collect_recovery_continuation.py')
    assert meta['protocol_sha256'] == sha(PROTOCOL)
    assert meta['reserved_development_schedule'] == [list(r) for r in DEVELOPMENT]
    assert [r[0] for r in DEVELOPMENT] == list(range(78300, 78340))
    assert not {r[0] for r in DEVELOPMENT} & (set(ROUTE_SEEDS) | {r[0] for r in COLLECTION})
    seal = prep / 'verified-recovery.json'
    audit = read_json(seal)
    smoke = read_json(prep / 'consumer-smoke.json')
    expected_smoke = dict(smoke_pass=True, optimizer_updates=0, batches_per_arm=3, batch_size=BATCH,
                          shared_route_slots=SHARED, replacement_slots=RECOVERY_SLOTS,
                          route_labels=len(route[-1]), recovery_labels=len(recovery[-1]), weights_unchanged=True,
                          checkpoint_sha256=sha(CHECKPOINT), verified_recovery_sha256=sha(seal),
                          batch_source_sha256=sha(HERE / 'recovery_batches.py'))
    assert all(smoke[k] == v for k, v in expected_smoke.items())
    support = np.array(list(audit['eligible_by_driver_action'].values()))
    assert audit['replay_gate'] and audit['verified'] == audit['scheduled'] == 40
    assert audit['teacher_only'] >= 4 and audit['teacher_only'] > audit['frozen_only']
    assert len(recovery[-1]) >= 128 and set(audit['eligible_by_driver_action']) == {'scripted', 'uniform'}
    assert (support.sum(0) > 0).all() and (support.sum(1) > 0).all()
    assert (OPT_SEED, UPDATES, BATCH, SHARED, RECOVERY_SLOTS, LR) == (2027, 256, 128, 112, 16, .001)
    assert len(schedule) == UPDATES
    rng = np.random.Generator(np.random.PCG64(2027))
    rec_rng = np.random.Generator(np.random.PCG64(2028))
    for route_idx, rec_idx in schedule:
        np.testing.assert_array_equal(route_idx, rng.choice(len(route[-1]), 128, replace=False))
        np.testing.assert_array_equal(rec_idx, rec_rng.choice(len(recovery[-1]), 16, replace=False))
        assert len(set(route_idx)) == BATCH and len(set(rec_idx)) == RECOVERY_SLOTS
    sources = [Path(__file__), PROTOCOL, MANIFEST, CHECKPOINT, seal, prep / 'consumer-smoke.json',
               prep / 'provenance.json', prep / 'fixtures/manifest.json', prep / 'episodes.jsonl',
               BENCHMARK / 'evaluate_policy.py', HERE / 'score_recovery_continuation.py',
               *(HERE / name for name in ('recovery_batches.py', 'train_pixel_policy.py', 'pixel_policy.py',
                                          'verify_recovery_continuation.py', 'collect_recovery_continuation.py',
                                          'verify_stall_recovery.py', 'confirm_pixel_policy.py'))]
    return {str(path.resolve().relative_to(ROOT)): sha(path) for path in sources}


def initialize():
    torch.manual_seed(OPT_SEED)
    model = load_cpu(CHECKPOINT).cuda().train()
    return model, torch.optim.AdamW(model.parameters(), lr=LR)


def update(model, optimizer, batch):
    pixels, targets = batch
    optimizer.zero_grad(set_to_none=True)
    loss = cross_entropy(model(pixels), targets)
    if not torch.isfinite(loss):
        raise FloatingPointError(f'Nonfinite cross entropy: {loss.item()}')
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
    optimizer.step()
    state = [tensor for values in optimizer.state.values() for tensor in values.values() if torch.is_tensor(tensor)]
    cpu_state = [tensor for tensor in state if not tensor.is_cuda]
    cuda_state = [tensor for tensor in state if tensor.is_cuda]
    if not (torch.stack([torch.isfinite(t).all() for t in [*model.parameters(), *cuda_state]]).all()
            and all(torch.isfinite(t).all() for t in cpu_state)):
        raise FloatingPointError('Nonfinite model parameters or AdamW state')
    return float(loss.detach()), float(grad.detach())


def save_weights(model, path):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state, path)
    loaded = load_cpu(path).state_dict()
    assert all(torch.equal(v, loaded[k]) for k, v in state.items())
    return sha(path)


async def main(prep, out):
    started = monotonic()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    device = torch.cuda.get_device_name()
    assert device == 'NVIDIA L4', device
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_default_dtype(torch.float32)
    route, recovery = load_route(), load_recovery(prep)
    schedule = list(matched_indices(len(route[-1]), len(recovery[-1])))
    inputs = preflight(prep, route, recovery, schedule)
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / 'batch-schedule.npz', route=np.stack([r for r, _ in schedule]),
             recovery=np.stack([r for _, r in schedule]))
    save(out / 'training-plan.json', dict(inputs=inputs, development=DEVELOPMENT, updates=UPDATES,
         seed=OPT_SEED, batch_size=BATCH, shared_route_slots=SHARED, replacement_slots=RECOVERY_SLOTS,
         lr=LR, gradient_clip=5, optimizer='AdamW defaults', precision='float32', device=device,
         pytorch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
         batch_schedule_sha256=sha(out / 'batch-schedule.npz')))
    with TemporaryDirectory(dir=out) as scratch:
        model, optimizer = initialize()
        loss, grad = update(model, optimizer, make_batch(route, recovery, *schedule[0], mixed=True, device='cuda'))
        save_weights(model, Path(scratch) / 'smoke.pt')
        del model, optimizer
    save(out / 'cuda-smoke.json', dict(updates=1, loss=loss, gradient_norm=grad, cpu_reload_equal=True))
    print('Finite real CUDA update and exact CPU reload passed; resetting to epoch 5', flush=True)
    table = qualia.table('tinydoom-recovery-continuation-training-v1', title='Matched recovery continuation training')
    final = {}
    with (out / 'training.jsonl').open('x', buffering=1) as log:
        for arm, mix in ARMS.items():
            model, optimizer = initialize()
            assert not optimizer.state
            rows = []
            for step, indices in enumerate(tqdm(schedule, desc=arm), 1):
                try:
                    loss, grad = update(model, optimizer, make_batch(route, recovery, *indices, mixed=mix, device='cuda'))
                except (RuntimeError, FloatingPointError) as error:
                    save(out / 'training-failure.json', dict(approach=arm, step=step, error=str(error)))
                    raise
                row = dict(approach=arm, step=step, loss=loss, gradient_norm=grad)
                log.write(json.dumps(row, allow_nan=False) + '\n')
                rows.append(row)
                if step == 1 or step % 16 == 0:
                    receipt = await table.write(rows, row_ids=[f"{arm}-{r['step']}" for r in rows])
                    if step == 1:
                        print('TRAINING RECEIPT:', receipt, flush=True)
                    rows.clear()
            assert step == UPDATES
            path = out / f'{arm}-step256.pt'
            final[arm] = dict(file=path.name, sha256=save_weights(model, path), updates=step)
            del model, optimizer
    assert all(sha(ROOT / path) == expected for path, expected in inputs.items())
    save(out / 'freeze.json', dict(final=final, selection='step256_only', baseline_sha256=sha(CHECKPOINT),
         training_plan_sha256=sha(out / 'training-plan.json'), cuda_smoke_sha256=sha(out / 'cuda-smoke.json'),
         train_seconds=monotonic() - started))
    print('FROZEN:', sha(out / 'freeze.json'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prep', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    asyncio.run(main(args.prep, args.output))
