"""Run the untouched CPU evaluator twice (baselines and frozen candidate) and verify outputs."""
import asyncio
from hashlib import file_digest
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from time import perf_counter

import qualia

ROOT = Path(__file__).resolve().parents[3]
CLONE = ROOT / 'TinyDoom-live-benchmark'
REL = Path('TinyDoom-research/live_handoff/benchmark')
BENCH = CLONE / REL
OUTPUT = ROOT / 'TinyDoom-research/results/live-policy-e185e43'
CODE = Path(__file__).resolve().parent
FIXTURE_SHA = 'f552c14758c6a718a27d0aed32970ecb82bf86eb08f07c1beaed889ffcaa55d6'
POPULATION = 'frozen development handoffs'
ADAPTER = 'pixel_policy:make_policy'
ANCHOR_FIELDS = ('anchor_id', 'seed', 'start_tic', 'start_rgb', 'start_remaining_tics')
ALT_TIMING = ('decision_us_p50', 'decision_us_p95')


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def summary(name, rows):
    return dict(approach=name, population=POPULATION, anchors=len(rows),
                successes=sum(row['goal'] for row in rows),
                timeouts=sum(row['outcome'] == 'engine_timeout' for row in rows),
                capped=sum(row['outcome'] == 'decision_cap' for row in rows),
                mean_raw_return=statistics.mean(row['raw_return'] for row in rows),
                mean_elapsed_tics=float(statistics.mean(row['elapsed_tics'] for row in rows)),
                median_policy_p95_us=float(statistics.median(row['decision_us_p95'] for row in rows)))


def stable(row):
    return {k: v for k, v in row.items() if k not in ALT_TIMING}


async def main():
    started = perf_counter()
    frozen, config = (read(OUTPUT / name) for name in ('frozen.json', 'config.json'))
    checkpoint = OUTPUT / frozen['selected_file']
    expected = {checkpoint: frozen['sha256'], OUTPUT / 'config.json': frozen['config_sha256'],
                OUTPUT / 'training_history.json': frozen['history_sha256'],
                BENCH / 'fixtures/manifest.json': FIXTURE_SHA}
    expected.update({CODE / name: sha for name, sha in config['source_sha256'].items()})
    if any(digest(path) != sha for path, sha in expected.items()):
        raise ValueError('Evaluation input failed hash verification')
    history = read(OUTPUT / 'training_history.json')
    candidates = history['candidates']
    if [row['epoch'] for row in candidates] != config['epochs']:
        raise ValueError('Missing scheduled checkpoint')
    for row in candidates:
        if (digest(OUTPUT / row['path']) != row['sha256'] or
            [r['seed'] for r in row['online']] != config['online_dev_seeds'] or
            sum(r['goal'] for r in row['online']) != row['goals'] or
            not math.isclose(statistics.mean(r['goal_tics'] if r['goal'] else 2100 for r in row['online']),
                             row['mean_capped_goal_tics'])):
            raise ValueError('Invalid checkpoint data or selection inputs')
    selected = min(candidates, key=lambda row: (-row['goals'], row['mean_capped_goal_tics'], row['epoch']))
    if any(frozen[k] != value for k, value in selected.items()):
        raise ValueError('Frozen checkpoint does not follow the selection rule')
    head = subprocess.check_output(['git', '-C', str(CLONE), 'rev-parse', 'HEAD'], text=True).strip()
    if head != config['benchmark_commit']:
        raise ValueError('Wrong benchmark checkout')
    subprocess.run(['git', 'diff', '--exit-code', 'HEAD'], cwd=CLONE, check=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=str(CODE), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               TINYDOOM_POLICY_CHECKPOINT=str(checkpoint))
    test_cmd = [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', str(REL / 'test_benchmark.py')]
    subprocess.run(test_cmd, cwd=CLONE, check=True, env=env)
    runner = [sys.executable, str(REL / 'evaluate_policy.py'), '--cap', '96', '--manifest', str(REL / 'fixtures/manifest.json')]
    paths = [OUTPUT / 'cpu-baselines.json', OUTPUT / 'cpu-policy.json']
    if any(path.exists() for path in paths):
        raise FileExistsError('CPU evaluator outputs already exist')
    commands = [runner + ['--output', str(paths[0])], runner + ['--policy', ADAPTER, '--output', str(paths[1])]]
    for command in commands:
        subprocess.run(command, cwd=CLONE, check=True, env=env)
    baselines, policy = [read(path) for path in paths]
    published = read(BENCH / 'baselines.json')
    header = ('manifest_sha256', 'decision_cap', 'fixture_counts')
    for k in header:
        if baselines[k] != policy[k] or baselines[k] != published[k]:
            raise ValueError(f'Mismatched evaluator header: {k}')
    if baselines['manifest_sha256'] != FIXTURE_SHA or baselines['decision_cap'] != 96:
        raise ValueError('Unexpected evaluation population')
    if set(baselines['policies']) != set(published['policies']) or set(policy['policies']) != {ADAPTER}:
        raise ValueError('Unexpected policy names')
    for name, rows in baselines['policies'].items():
        if [stable(r) for r in rows] != [stable(r) for r in published['policies'][name]]:
            raise ValueError(f'Baseline replay differs from published data: {name}')
    identities = [tuple(row[k] for k in ANCHOR_FIELDS) for row in baselines['policies']['uniform']]
    if len(identities) != len(set(identities)) or len(identities) != baselines['fixture_counts']['usable']:
        raise ValueError('Duplicate or missing usable anchors')
    methods = {'pixel_bc': policy['policies'][ADAPTER], **baselines['policies']}
    for name, rows in methods.items():
        if [tuple(r[k] for k in ANCHOR_FIELDS) for r in rows] != identities:
            raise ValueError(f'Different starting state for {name}')
        for r in rows:
            if not (1 <= r['decisions'] <= 96 and 0 < r['elapsed_tics'] <= 4 * r['decisions'] and
                    math.isfinite(r['raw_return']) and 0 <= r['decision_us_p50'] <= r['decision_us_p95'] and
                    r['goal'] == (r['tics_to_goal'] is not None)):
                raise ValueError(f'Invalid scoring row for {name}: {r}')
    if digest(checkpoint) != frozen['sha256']:
        raise ValueError('Evaluated checkpoint changed')
    records = [summary(name, rows) for name, rows in methods.items()]
    artifacts = [*paths, checkpoint, OUTPUT / 'frozen.json', OUTPUT / 'config.json',
                 OUTPUT / 'training_history.json', OUTPUT / 'preflight.json', CODE / 'pixel_policy.py',
                 CODE / 'train_pixel_policy.py', Path(__file__).resolve()]
    declared = dict(line.split('==') for line in (CLONE / 'requirements.txt').read_text().splitlines() if '==' in line)
    resolved = {name: version(name) for name in declared}
    differences = {name: {'declared': pin, 'resolved': resolved[name]} for name, pin in declared.items()
                   if resolved[name] != pin}
    report = dict(manifest_sha256=FIXTURE_SHA, benchmark_commit=head, decision_cap=96,
                  fixture_counts=baselines['fixture_counts'], anchor_seeds=[row[1] for row in identities],
                  baselines_match_published_except_latency=True, selected_epoch=frozen['epoch'],
                  optimizer_seed=config['optimizer_seed'], resolved_cpu_platform=platform.platform(),
                  cpu_seconds=perf_counter() - started, python=sys.version.split()[0],
                  versions=resolved, declared_pin_differences=differences,
                  artifacts_sha256={str(p.relative_to(ROOT)): digest(p) for p in artifacts},
                  repeats_per_anchor_per_policy=1, confirmation_opened=False, records=records)
    audit = OUTPUT / 'cpu-benchmark-audit.json'
    audit.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    if read(audit)['artifacts_sha256'] != {str(p.relative_to(ROOT)): digest(p) for p in artifacts}:
        raise ValueError('Audit artifact hashes failed readback')
    print(json.dumps(records, indent=2), flush=True)
    table = qualia.table('tinydoom-e185e43-policy-benchmark-v1', title='CPU handoff benchmark results')
    print(await table.write(records, row_ids=[f'{r["approach"]}:{POPULATION}' for r in records]), flush=True)
    dev_table = qualia.table('tinydoom-e185e43-bc-online-dev-v1', title='Online development checkpoint selection')
    dev = [{**{k: r[k] for k in ('epoch', 'goals', 'mean_capped_goal_tics')},
            'resets': len(r['online']), 'selected': r['epoch'] == selected['epoch']} for r in candidates]
    print(await dev_table.write(dev, row_ids=[f'epoch-{r["epoch"]}' for r in dev]), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
