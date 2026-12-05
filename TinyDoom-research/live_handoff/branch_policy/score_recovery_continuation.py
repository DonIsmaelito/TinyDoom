"""Score the frozen, matched final policies once on the reserved synthetic development handoffs."""
import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import platform
from time import monotonic

import numpy as np
import qualia
import torch
from tqdm import tqdm
import vizdoom as vzd

from collect_recovery_continuation import DEVELOPMENT
from confirm_pixel_policy import save, sha
from pixel_policy import callback, load_cpu
from probe_stall_recovery import CAP, CHECKPOINT, PINNED, ROOT, provenance
from environment import load_manifest
from evaluate_policy import score
from record import record
from verify_recovery_continuation import check_missing, read_json

POPULATION = 'fresh_recovery_development'
APPROACHES = ('frozen_epoch5', 'route_only', 'recovery')
START_FIELDS = ('seed', 'anchor_id', 'start_tic', 'start_rgb', 'start_remaining_tics')
STATUS = ('usable', 'terminal_before_release', 'terminal_during_delay', 'replay_mismatch')


def frozen_inputs(out):
    freeze = read_json(out / 'freeze.json')
    plan = read_json(out / 'training-plan.json')
    assertions = ('training-plan.json', 'cuda-smoke.json', 'batch-schedule.npz')
    expected = (freeze['training_plan_sha256'], freeze['cuda_smoke_sha256'], plan['batch_schedule_sha256'])
    assert all(sha(out / name) == digest for name, digest in zip(assertions, expected, strict=True))
    assert all(sha(ROOT / name) == digest for name, digest in plan['inputs'].items())
    assert freeze['selection'] == 'step256_only' and plan['updates'] == 256
    assert plan['development'] == [list(r) for r in DEVELOPMENT]
    assert set(freeze['final']) == set(APPROACHES[1:])
    assert freeze['baseline_sha256'] == sha(CHECKPOINT) == PINNED[CHECKPOINT]
    checkpoints = {'frozen_epoch5': CHECKPOINT}
    for arm, info in freeze['final'].items():
        assert info['file'] == f'{arm}-step256.pt' and info['updates'] == 256
        checkpoints[arm] = out / info['file']
        assert sha(checkpoints[arm]) == info['sha256']
    return checkpoints


def record_anchors(out):
    fixtures = out / 'fixtures'
    fixtures.mkdir(exist_ok=False)
    rows = [record(fixtures, *spec) for spec in tqdm(DEVELOPMENT, desc='Recording reserved handoffs')]
    path = fixtures / 'manifest.json'
    save(path, {'schema': 1, 'vizdoom': vzd.__version__, 'anchors': rows})
    (fixtures / 'manifest.sha256').write_text(f'{sha(path)}  manifest.json\n')
    verified = load_manifest(path)['anchors']
    for row, spec in zip(verified, DEVELOPMENT, strict=True):
        assert tuple(row[k] for k in ('seed', 'driver', 'planned_release_limit', 'idle_decisions')) == spec
        assert row['status'] in STATUS and row['status'] != 'replay_mismatch'
        if row['status'] != 'usable':
            check_missing(row)
    return path, verified


def compare(results, drivers):
    recovered = np.array([r['goal'] for r in results['recovery']], dtype=np.int8)
    rng = np.random.default_rng(2027)
    strata = [np.flatnonzero(drivers == driver) for driver in ('scripted', 'uniform')]
    samples = np.concatenate([rng.choice(group, (10_000, len(group))) for group in strata if len(group)], axis=1)
    comparisons = []
    for arm in ('route_only', 'frozen_epoch5'):
        control = np.array([r['goal'] for r in results[arm]], dtype=np.int8)
        delta = recovered - control
        low, high = np.quantile(delta[samples].mean(axis=1), [.025, .975])
        comparisons.append(dict(comparator=arm, population=POPULATION, anchors=len(delta),
                                wins=int((delta == 1).sum()), losses=int((delta == -1).sum()),
                                both_goals=int((recovered & control).sum()),
                                neither_goal=int(((recovered == 0) & (control == 0)).sum()),
                                net_pickups=int(delta.sum()), goal_rate_difference=float(delta.mean()),
                                bootstrap_low=float(low), bootstrap_high=float(high)))
    return comparisons


async def main(out):
    started = monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_available()
    assert vzd.__version__ == '1.3.3' and not (out / 'fixtures').exists()
    checkpoints = frozen_inputs(out)
    models = {arm: load_cpu(checkpoints[arm]) for arm in APPROACHES}
    meta = provenance(DEVELOPMENT)
    assert meta['decision_cap'] == CAP == 96
    save(out / 'evaluation-start.json', dict(benchmark=meta, freeze_sha256=sha(out / 'freeze.json'),
         hostname=platform.node(), machine=platform.machine(), cpu=platform.processor(),
         torch_threads=torch.get_num_threads(), pytorch=str(torch.__version__), cuda_hidden=True))
    manifest, anchors = record_anchors(out)
    status = Counter(r['status'] for r in anchors)
    usable = [r for r in anchors if r['status'] == 'usable']
    assert usable
    drivers = np.array([r['driver'] for r in usable])
    results = {}
    for arm, model in models.items():
        rows = [score(r, manifest.parent, lambda: callback(model), CAP)
                for r in tqdm(usable, desc=f'Scoring {arm}')]
        for row, anchor in zip(rows, usable, strict=True):
            assert row['seed'] == anchor['seed'] and 1 <= row['decisions'] <= CAP
            assert row['goal'] == (row['tics_to_goal'] is not None)
            row['driver'] = anchor['driver']
        results[arm] = rows
    starts = [[tuple(r[k] for k in START_FIELDS) for r in results[arm]] for arm in APPROACHES]
    assert all(start == starts[0] for start in starts)
    save(out / 'paired-scores.json', dict(decision_cap=CAP, manifest_sha256=sha(manifest), policies=results))
    summaries, per_driver = [], {}
    for arm, rows in results.items():
        summaries.append(dict(approach=arm, population=POPULATION, anchors=len(rows),
                              goals=sum(r['goal'] for r in rows),
                              timeouts=sum(r['outcome'] in ('timeout', 'engine_timeout') for r in rows),
                              capped=sum(r['outcome'] == 'decision_cap' for r in rows),
                              mean_raw_return=float(np.mean([r['raw_return'] for r in rows])),
                              mean_elapsed_tics=float(np.mean([r['elapsed_tics'] for r in rows])),
                              median_policy_p95_us=float(np.median([r['decision_us_p95'] for r in rows]))))
        per_driver[arm] = {driver: dict(anchors=sum(r['driver'] == driver for r in rows),
                                        goals=sum(r['goal'] for r in rows if r['driver'] == driver))
                           for driver in ('scripted', 'uniform')}
    comparisons = compare(results, drivers)
    assert frozen_inputs(out) == checkpoints
    summary = dict(summaries=summaries, comparisons=comparisons, per_driver=per_driver,
                   scheduled=len(anchors), status_counts={key: status[key] for key in STATUS},
                   status_by_driver={driver: {key: sum(r['driver'] == driver and r['status'] == key for r in anchors)
                                              for key in STATUS} for driver in ('scripted', 'uniform')},
                   bootstrap_draws=10_000, bootstrap_seed=2027, evaluation_seconds=monotonic() - started,
                   gate_pass=all(c['net_pickups'] > 0 for c in comparisons) and comparisons[0]['bootstrap_low'] > 0,
                   manifest_sha256=sha(manifest), paired_scores_sha256=sha(out / 'paired-scores.json'),
                   frozen_sha256=sha(out / 'freeze.json'))
    save(out / 'summary.json', summary)
    table = qualia.table('tinydoom-recovery-continuation-dev-v1', title='Recovery continuation development performance')
    results_receipt = await table.write(summaries, row_ids=[r['approach'] for r in summaries])
    print('RESULTS RECEIPT:', results_receipt, flush=True)
    paired = qualia.table('tinydoom-recovery-continuation-pairs-v1', title='Paired pickup changes after recovery continuation')
    pairs_receipt = await paired.write(comparisons, row_ids=[c['comparator'] for c in comparisons])
    print('PAIRED RECEIPT:', pairs_receipt, flush=True)
    assert len((await table.read())['rows']) == len(summaries)
    assert len((await paired.read())['rows']) == len(comparisons)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    asyncio.run(main(parser.parse_args().output))
