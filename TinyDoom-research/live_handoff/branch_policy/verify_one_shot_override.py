"""Verify persisted override outcomes and optionally capture cohort diagnostics."""
import argparse
import asyncio
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import qualia

ARMS = ('epoch5', 'recovery', 'override')
POPULATION = 'fresh_synthetic_development_78400_78439_usable'


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(out):
    frozen = load(out / 'freeze.json')
    summary = load(out / 'summary.json')
    paths = {'freeze': out / 'freeze.json', 'manifest': out / 'fixtures/manifest.json',
             'per_anchor': out / 'per-anchor.jsonl'}
    for key, path in paths.items():
        assert digest(path) == summary[f'{key}_sha256']
    assert (paths['manifest'].with_suffix('.sha256')).read_text().split()[0] == summary['manifest_sha256']
    for key, file in [('protocol', 'one_shot_override_protocol.md'), ('evaluator', 'test_one_shot_override.py')]:
        assert digest(Path(__file__).with_name(file)) == frozen[f'{key}_sha256']
    manifest = load(paths['manifest'])
    rows = [json.loads(line) for line in paths['per_anchor'].read_text().splitlines()]
    schedule = frozen['benchmark']['schedule']
    cap = frozen['benchmark']['decision_cap']
    assert len(rows) == len(schedule) == summary['scheduled'] == 40
    counts = Counter(row['status'] for row in rows)
    assert counts == Counter(summary['status_counts']) and not counts['replay_mismatch']
    for row, anchor, spec in zip(rows, manifest['anchors'], schedule, strict=True):
        keys = ('seed', 'driver', 'planned_release_limit', 'idle_decisions')
        assert [row[k] for k in keys] == [anchor[k] for k in keys] == spec
        assert row['status'] == anchor['status'] and row['anchor'] == anchor['anchor']
        if row['status'] != 'usable':
            assert row['reason'] and 'policies' not in row
            continue
        assert row['reason'] is None
        p = row['policies']
        for arm in ARMS:
            r, trace = p[arm], p[arm]['trace']
            assert len(trace) == r['decisions'] == len(r['callback_us']) and 1 <= len(trace) <= cap
            assert r['start_rgb'] == anchor['observation_sha256']
            assert r['start_remaining_tics'] == anchor['anchor']['remaining_tics']
            assert trace[0]['pre_tic'] == r['start_tic'] == anchor['anchor']['episode_tic']
            assert all(x['post_tic'] == y['pre_tic'] for x, y in zip(trace, trace[1:]))
            assert trace[-1]['post_tic'] - r['start_tic'] == r['elapsed_tics']
            assert trace[-1]['goal_tic'] == (r['start_tic'] + r['tics_to_goal'] if r['goal'] else None)
            assert r['outcome'] == (trace[-1]['native_end'] or 'decision_cap')
            assert r['raw_return'] == sum(step['reward'] for step in trace)
        base, rec, override = [p[a]['trace'] for a in ARMS]
        first = next((i for i, (b, r) in enumerate(zip(base, rec)) if b['action'] != r['action']), None)
        triggered = first is not None and base[first]['action'] == 0 and rec[first]['action'] in (1, 2)
        assert triggered == row['triggered']
        if first is None:
            assert base == rec and row['first_disagreement'] is None
        else:
            assert row['first_disagreement'] == dict(decision=first + 1, epoch5=base[first]['action'],
                                                    recovery=rec[first]['action'], triggered=triggered)
            assert base[:first] == rec[:first] == override[:first]
            assert base[first]['rgb_sha256'] == rec[first]['rgb_sha256'] == override[first]['rgb_sha256']
        assert row['consultations'] == (first + 1 if first is not None else len(rec))
        if triggered:
            assert override[first]['action'] == 0
        else:
            assert rec == override
    usable = [row for row in rows if row['status'] == 'usable']
    indicators = {a: np.array([int(r['policies'][a]['goal']) for r in usable]) for a in ARMS}
    by_driver = np.array([r['driver'] for r in usable])
    rng = np.random.default_rng(frozen['bootstrap_seed'])
    samples = np.hstack([rng.choice(ids, size=(frozen['bootstrap_draws'], len(ids)))
                         for driver in ('scripted', 'uniform') if len(ids := np.flatnonzero(by_driver == driver))])
    for arm, row in zip(ARMS, summary['arm_results'], strict=True):
        p = [r['policies'][arm] for r in usable]
        assert row['approach'] == arm and row['anchors'] == len(usable) and row['goals'] == indicators[arm].sum()
        assert row['caps'] == sum(x['outcome'] == 'decision_cap' for x in p)
        assert row['timeouts'] == sum(x['outcome'] in ('timeout', 'engine_timeout') for x in p)
        assert row['median_policy_p95_us'] == np.median([x['decision_us_p95'] for x in p])
    for arm, row in zip(('recovery', 'epoch5'), summary['paired_results'], strict=True):
        differences = indicators['override'] - indicators[arm]
        bootstrap = np.quantile(differences[samples].mean(axis=1), [0.025, 0.975])
        assert row['comparator'] == arm and row['difference'] == differences.mean()
        assert (row['gained'], row['broken'], row['net_pickups']) == (sum(differences > 0), sum(differences < 0), sum(differences))
        assert np.array_equal(bootstrap, [row['bootstrap_low'], row['bootstrap_high']])
    primary, secondary = summary['paired_results']
    assert summary['gate_pass'] == (primary['bootstrap_low'] > 0 and secondary['net_pickups'] > 0)
    triggers = sum(r['triggered'] for r in usable)
    firsts = sum(r['first_disagreement'] is not None for r in usable)
    assert (triggers, triggers / len(usable), firsts, len(usable) - triggers) == (
        summary['triggers'], summary['trigger_fraction'], summary['first_disagreements'], summary['no_trigger_replay_matches'])
    return dict(population=POPULATION, scheduled=len(rows), usable=len(usable),
                terminal_before_release=counts['terminal_before_release'], terminal_during_delay=counts['terminal_during_delay'],
                replay_mismatch=counts['replay_mismatch'], triggers=triggers, trigger_fraction=triggers / len(usable),
                first_disagreements=firsts, exact_no_trigger_matches=len(usable) - triggers, gate_pass=summary['gate_pass'])


async def main(out, publish):
    diagnostic = verify(out)
    print(json.dumps(diagnostic, indent=2))
    if publish:
        table = qualia.table('tinydoom-override-integrity-v1', title='One-shot override replay and trigger checks')
        receipt = await table.write([diagnostic], row_ids=['cohort'])
        print(receipt, flush=True)
        rows = (await table.read())['rows']
        assert len(rows) == 1 and all(rows[0][k] == v for k, v in diagnostic.items())
        (out / 'integrity-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    asyncio.run(main(args.out, args.publish))
