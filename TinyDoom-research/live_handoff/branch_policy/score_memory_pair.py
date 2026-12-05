"""Score sealed CPU policies on one fresh, replay-verified development schedule."""
import argparse
import asyncio
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import qualia
import torch
from tqdm import tqdm

from memory_policy import RGBStream
from pixel_policy import callback, load_cpu
from smoke_memory_training import DEFAULT, MemoryPolicy, hash_bytes, hash_file, provenance, record, replay, write_json
from train_memory_pair import OUT
from probe_stall_recovery import CHECKPOINT
from environment import IDLE, Round

MODELS = {}
BASELINE = None


def initialize(output, model_directory, checkpoints):
    global BASELINE
    torch.set_num_threads(1)
    scratch = output/'workers'/str(os.getpid())
    scratch.mkdir(parents=True)
    os.chdir(scratch)
    for item in checkpoints:
        model = MemoryPolicy().train(False)
        path = model_directory/item['path']
        assert hash_file(path) == item['sha256']
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        MODELS[f"{item['arm']}-{item['seed']}"] = model
    BASELINE = callback(load_cpu(CHECKPOINT))


def prefix_rgb(row, directory):
    with replay(row, directory) as anchor:
        expected, anchor_labels = anchor.history(), anchor.labels()
    with Round(row['seed']) as game:
        images = [game.frames[-1].copy()]
        for i, buttons in enumerate(row['prefix'], 1):
            assert i <= row['release_index'] or tuple(buttons) == IDLE
            game.advance(buttons)
            assert not game.end
            images.append(game.frames[-1].copy())
        assert anchor_labels == game.labels()
    np.testing.assert_array_equal(np.stack(images[-4:]), expected)
    return torch.from_numpy(np.stack(images))


@torch.inference_mode()
def make_controller(name, prefix):
    if name == 'epoch5':
        return lambda game: BASELINE(game.history())
    if name.startswith('reset-'):
        arm, key = 'continuous', name.replace('reset-', 'continuous-')
    else:
        arm, key = name.split('-')[0], name
    stream = RGBStream(MODELS[key], arm)
    if name.startswith('continuous-'):
        # Warm only through the observation preceding takeover. Feed takeover once.
        _, stream.hidden = stream.model(prefix[:-1].unsqueeze(0))
    elif arm == 'four':
        for frame in prefix[-4:-1]:
            stream.observe(frame)
    return lambda game: int(stream.observe(torch.from_numpy(game.frames[-1])).argmax())


def drive(row, fixtures, name, prefix):
    choose = make_controller(name, prefix)
    durations, actions, ticks = [], [], []
    first_decision = None
    with replay(row, fixtures) as game:
        start = game.tic
        fingerprint = hash_bytes(game.history().tobytes())
        while not game.end:
            before = perf_counter()
            action = choose(game)
            durations.append(perf_counter()-before)
            actions.append(action)
            game.step(action)
            ticks.append(game.tic-start)
            if game.goal_tic is not None and first_decision is None:
                first_decision = len(actions)
            assert len(actions) <= 525
        return dict(pickup_decision=first_decision, first_pickup_tic=game.goal_tic,
                    outcome=game.end, elapsed_tics=game.tic-start, actions=actions, action_end_tics=ticks,
                    latency_seconds=durations, start_rgb_sha256=fingerprint)


def evaluate_one(job):
    fixtures, spec = job
    row = record(fixtures, *spec)
    if row['status'] == 'replay_mismatch':
        raise ValueError(f"Replay mismatch: {row['seed']}")
    runs = {}
    if row['status'] == 'usable':
        prefix = prefix_rgb(row, fixtures)
        names = ['epoch5', *MODELS, *(n.replace('continuous-', 'reset-') for n in MODELS if n.startswith('continuous-'))]
        runs = {name:drive(row, fixtures, name, prefix) for name in names}
        assert len({run['start_rgb_sha256'] for run in runs.values()}) == 1
    return dict(fixture=row, runs=runs)


def success(run, horizon):
    step = run['pickup_decision']
    return step is not None and (horizon == 'native' or step <= 96)


def paired_interval(rows, deltas):
    rng = np.random.default_rng(2027)
    draws = np.zeros(10_000)
    for driver in ('scripted', 'uniform'):
        sample = np.array([delta for row, delta in zip(rows, deltas, strict=True) if row['fixture']['driver'] == driver])
        if len(sample):
            draws += rng.choice(sample, size=(len(draws), len(sample))).sum(axis=1)
    return tuple(float(x) for x in np.quantile(draws/len(rows), [.025, .975]))


def summarize(name, rows, seed, horizon):
    keys = [f'four-{seed}', f'continuous-{seed}', f'reset-{seed}', 'epoch5']
    four, full, reset, old = (np.array([success(r['runs'][k], horizon) for r in rows], dtype=bool) for k in keys)
    delta = full.astype(int)-four
    lo, hi = paired_interval(rows, delta)
    latency = {f'{tag}_p95_ms':float(1000*np.quantile([v for row in rows for v in row['runs'][k]['latency_seconds']], .95))
               for tag, k in zip(('four','continuous','reset','epoch5'), keys, strict=True)}
    return dict(group=name, seed=seed, horizon=horizon, usable=len(rows), four=int(four.sum()), continuous=int(full.sum()),
                reset=int(reset.sum()), epoch5=int(old.sum()), continuous_only=int((full & ~four).sum()),
                four_only=int((four & ~full).sum()), both=int((full & four).sum()), neither=int((~full & ~four).sum()),
                gain=float(delta.mean()), paired_ci_low=lo, paired_ci_high=hi,
                continuous_only_vs_reset=int((full & ~reset).sum()), reset_only_vs_continuous=int((reset & ~full).sum()),
                **latency)


def breakdown(episodes, seeds):
    usable = [e for e in episodes if e['runs']]
    def rem(ep):
        return ep['fixture']['anchor']['remaining_tics']
    groups = [('all', usable), ('gt384', [e for e in usable if rem(e)>384])]
    for a,b in ((1,384), (385,1050), (1051,2100)):
        for idle in (0,70):
            groups.append((f'{a}-{b}:idle{idle}', [e for e in usable if a<=rem(e)<=b and e['fixture']['idle_decisions']==idle]))
    return [summarize(name, rows, seed, horizon) for name, rows in groups if rows
            for seed in seeds for horizon in ('native', 'cap96')]


async def main(smoke, workers):
    model_dir = OUT.with_name(OUT.name+'-smoke') if smoke else OUT
    output = model_dir/('scoring-smoke' if smoke else 'development')
    source = json.loads((DEFAULT/'freeze.json').read_text())
    final = json.loads((model_dir/'final-checkpoints.json').read_text())
    training = json.loads((model_dir/'training-freeze.json').read_text())
    assert final['training_plan_sha256'] == hash_file(model_dir/'training-freeze.json')
    assert training['source_freeze_sha256'] == hash_file(DEFAULT/'freeze.json')
    assert training['smoke'] == smoke
    assert len(final['checkpoints']) == (2 if smoke else 4)
    assert all(hash_file(model_dir/c['path']) == c['sha256'] for c in final['checkpoints'])
    plan = source['training_schedule'][:2] if smoke else source['development_schedule']
    if not smoke:
        assert training['passes'] == 5 and {c['updates'] for c in final['checkpoints']} == {2330}
        assert not set(training['episode_seeds']) & {r[0] for r in plan}
    pinned = provenance(plan)['sha256']
    assert all(source['sha256'][key] == value for key, value in pinned.items())
    output.mkdir(parents=True, exist_ok=False)
    fixtures = output/'fixtures'
    fixtures.mkdir()
    write_json(output/'evaluation-freeze.json', dict(schedule=plan, checkpoint_manifest_sha256=hash_file(model_dir/'final-checkpoints.json'),
                                                      analysis='paired native above 384 remaining tics',
                                                      source_sha256=hash_file(Path(__file__)), checkpoints=final['checkpoints']))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn'), initializer=initialize,
                             initargs=(output, model_dir, final['checkpoints'])) as pool:
        jobs = [(fixtures, entry) for entry in plan]
        episodes = list(tqdm(pool.map(evaluate_one, jobs), total=len(jobs), desc='Paired native controller replays'))
    assert [e['fixture']['seed'] for e in episodes] == [entry[0] for entry in plan]
    status = dict(Counter(e['fixture']['status'] for e in episodes))
    rows = breakdown(episodes, training['seeds'])
    write_json(output/'outcomes.json', dict(status=status, rows=rows, episodes=episodes))
    print(json.dumps(dict(status=status, primary=[r for r in rows if r['group'] in ('all','gt384')]), indent=2), flush=True)
    if not smoke:
        table = qualia.table('tinydoom-memory-paired-development-v1', title='Paired RGB memory pickup outcomes')
        print(await table.write(rows, row_ids=[f"{r['group']}:{r['seed']}:{r['horizon']}" for r in rows]), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    arguments = parser.parse_args()
    asyncio.run(main(arguments.smoke, arguments.workers))
