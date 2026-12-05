"""Continue paired four-frame checkpoints with equal common and supplement budgets."""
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

from collect_memory_corpus import CORPUS
from pilot_matched_supervision import OUT as PILOT, ARMS
from smoke_memory_training import MemoryPolicy, hash_file, write_json
from train_memory_pair import OUT as MEMORY, save_model, state_hash

OUT = PILOT.with_name('live-policy-supervision-paired-v1')
UPDATES, COMMON, EXTRA = 448, 24, 8
SEEDS = (0, 1)
LR = 0.001


def describe_inputs():
    pilot = json.loads((PILOT/'pilot.json').read_text())
    assert pilot['gate_passed']
    pairs = [e for e in pilot['episodes'] if e['paired']]
    corpus = [r for r in json.loads((CORPUS/'collection.json').read_text()) if r['status']=='usable']
    prior = json.loads((MEMORY/'final-checkpoints.json').read_text())
    checkpoints = {str(r['seed']):r for r in prior['checkpoints'] if r['arm']=='four'}
    assert set(checkpoints) == set(map(str, SEEDS))
    for r in checkpoints.values():
        assert hash_file(MEMORY/r['path']) == r['sha256'] and r['updates'] == 2330
    return pairs, corpus, checkpoints


def make_plan(pairs, corpus, checkpoints):
    n_base = sum(r['teacher_labels'] for r in corpus)
    n_extra = sum(r['matched_labels'] for r in pairs)
    orders = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        common = rng.permutation(n_base)[:UPDATES*COMMON]
        assert len(common) == UPDATES*COMMON
        extra = np.concatenate([rng.permutation(n_extra) for _ in range((UPDATES*EXTRA+n_extra-1)//n_extra)])[:UPDATES*EXTRA]
        orders[str(seed)] = dict(common=common.tolist(), extra=extra.tolist())
    return dict(device='cpu', updates=UPDATES, common_per_update=COMMON, supplement_per_update=EXTRA,
                learning_rate=LR, optimizer='Adam', checkpoint_rule='final update only', seeds=list(SEEDS),
                paired_evaluation=dict(primary='native pickup with >384 tics', secondary=['cap96','all usable'],
                                       advancement='learner positive versus route at both seeds and no losses versus starting checkpoint'),
                pilot_sha256=hash_file(PILOT/'pilot.json'), pilot_freeze_sha256=hash_file(PILOT/'freeze.json'),
                corpus_sha256=hash_file(CORPUS/'collection.json'), source_sha256=hash_file(Path(__file__)),
                initial_checkpoints=checkpoints, orders=orders)


def load_pairs(rows):
    result = {arm:[] for arm in ARMS}
    for row in tqdm(rows, desc='Checking matched label archives'):
        path = PILOT/row['path']
        assert hash_file(path) == row['sha256']
        with np.load(path, allow_pickle=False) as item:
            np.testing.assert_array_equal(item['route_tic'], item['learner_tic'])
            for arm in ARMS:
                x, y = (torch.from_numpy(item[f'{arm}_{k}']) for k in ('rgb','target'))
                assert len(x) == len(y) == row['matched_labels']
                result[arm].append((x,y))
    return {a:tuple(torch.cat(column) for column in zip(*parts, strict=True)) for a,parts in result.items()}


def load_common(rows):
    total = sum(r['teacher_labels'] for r in rows)
    x = torch.empty((total,4,64,64,3), dtype=torch.uint8)
    y = torch.empty(total, dtype=torch.long)
    offset = 0
    for row in tqdm(rows, desc='Loading common teacher corpus'):
        path = CORPUS/row['path']
        assert hash_file(path) == row['sha256']
        with np.load(path, allow_pickle=False) as item:
            a = int(item['takeover'])
            count = len(item['target'])
            rgb = torch.from_numpy(item['rgb'][a-3:])
            windows = rgb.unfold(0,4,1).movedim(-1,1)
            assert len(windows) == count == row['teacher_labels']
            x[offset:offset+count].copy_(windows)
            y[offset:offset+count] = torch.from_numpy(item['target'])
            offset += count
    assert offset == total
    return x,y


def batch(common, variant, indices):
    a,b = indices
    return tuple(torch.cat((c[a], v[b])) for c,v in zip(common, variant, strict=True))


def get_logits(model, x):
    return model(x)[0][:,-1]


def init(item):
    network = MemoryPolicy()
    file = MEMORY/item['path']
    assert hash_file(file) == item['sha256']
    network.load_state_dict(torch.load(file, map_location='cpu', weights_only=True))
    return network


def init_order(order):
    return tuple(zip(torch.tensor(order['common']).reshape(UPDATES,COMMON),
                     torch.tensor(order['extra']).reshape(UPDATES,EXTRA), strict=True))


async def main(preflight):
    torch.set_num_threads(1)
    pairs, base_rows, checkpoints = describe_inputs()
    frozen = make_plan(pairs, base_rows, checkpoints)
    if preflight:
        OUT.mkdir(parents=True, exist_ok=False)
        write_json(OUT/'training-freeze.json', frozen)
    else:
        assert frozen == json.loads((OUT/'training-freeze.json').read_text())
        assert (OUT/'data-preflight.json').exists() and not (OUT/'final-checkpoints.json').exists()
    common = load_common(base_rows)
    variants = load_pairs(pairs)
    for y in (common[1], *(values[1] for values in variants.values())):
        assert y.dtype == torch.long and y.min() >= 0 and y.max() <= 2
    if preflight:
        result = []
        for seed in SEEDS:
            order = init_order(frozen['orders'][str(seed)])
            model = init(checkpoints[str(seed)])
            for location in (0, UPDATES-1):
                (x,y), (u,v) = (batch(common, variants[a], order[location]) for a in ARMS)
                assert x.shape == u.shape == (COMMON+EXTRA,4,64,64,3)
                assert torch.equal(x[:COMMON],u[:COMMON]) and torch.equal(y[:COMMON],v[:COMMON])
                with torch.no_grad():
                    assert all(torch.isfinite(get_logits(model, w)).all() for w in (x,u))
                result.append(dict(seed=seed, batch=location, common_equal=True, supplement_indices_equal=True,
                                   batch_size=len(y), finite_logits=True))
        write_json(OUT/'data-preflight.json', result)
        print(json.dumps(result, indent=2), flush=True)
        return
    started = perf_counter()
    table = qualia.table('tinydoom-matched-supervision-training-v1', title='Matched supervision training metrics')
    checkpoints_out, logs = [], []
    for seed in SEEDS:
        seed_key = str(seed)
        order = init_order(frozen['orders'][seed_key])
        for arm in ARMS:
            model = init(checkpoints[seed_key])
            initial = state_hash(model)
            optimizer = torch.optim.Adam(model.parameters(), lr=LR)
            recent = output = OUT/f'{arm}-{seed}-latest.pt'
            running_loss, correct, peak = 0.0, 0, 0.0
            block_start, arm_start = perf_counter(), perf_counter()
            for index, ids in enumerate(tqdm(order, desc=f'{arm}, seed {seed}'), 1):
                x,y = batch(common, variants[arm], ids)
                optimizer.zero_grad(set_to_none=True)
                logits = get_logits(model, x)
                loss = F.cross_entropy(logits,y)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite loss')
                loss.backward()
                grad = float(torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in model.parameters()])))
                if not np.isfinite(grad):
                    raise FloatingPointError('Non-finite gradient')
                optimizer.step()
                running_loss += float(loss.detach())
                correct += int((logits.detach().argmax(dim=-1)==y).sum())
                peak = max(grad,peak)
                if index % 64 == 0:
                    assert all(torch.isfinite(p).all() for p in model.parameters())
                    row = dict(seed=seed, arm=arm, update=index, cross_entropy=running_loss/64,
                               teacher_label_accuracy=correct/(64*len(y)), peak_grad_l2=peak,
                               seconds=perf_counter()-block_start)
                    logs.append(row)
                    await table.write([row])
                    write_json(OUT/'training-history.json', logs)
                    save_model(recent, model)
                    running_loss, correct, peak = 0.0, 0, 0.0
                    block_start = perf_counter()
            final = OUT/f'{arm}-{seed}-final.pt'
            os.replace(output, final)
            restored = MemoryPolicy()
            restored.load_state_dict(torch.load(final, map_location='cpu', weights_only=True))
            assert state_hash(restored) == state_hash(model)
            with torch.no_grad():
                torch.testing.assert_close(get_logits(restored,x[:3]),get_logits(model,x[:3]),atol=0,rtol=0)
            checkpoints_out.append(dict(seed=seed,arm=arm,path=final.name,sha256=hash_file(final),initial_hash=initial,
                                        updates=UPDATES,common=UPDATES*COMMON,supplement=UPDATES*EXTRA,seconds=perf_counter()-arm_start))
        assert checkpoints_out[-1]['initial_hash'] == checkpoints_out[-2]['initial_hash']
    seal = dict(checkpoints=checkpoints_out, training_plan_sha256=hash_file(OUT/'training-freeze.json'),
                wall_seconds=perf_counter()-started)
    write_json(OUT/'final-checkpoints.json',seal)
    print(await table.flush(), flush=True)
    print(json.dumps(seal,indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true')
    asyncio.run(main(parser.parse_args().preflight))
