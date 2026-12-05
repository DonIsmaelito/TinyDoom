"""Check saved recovery continuation results without opening any simulator episodes."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from score_recovery_continuation import APPROACHES, STATUS, frozen_inputs, read_json, sha


def audit(out):
    frozen_inputs(out)
    freeze, start = (read_json(out / f'{name}.json') for name in ('freeze', 'evaluation-start'))
    summary = read_json(out / 'summary.json')
    manifest = out / 'fixtures/manifest.json'
    raw = read_json(out / 'paired-scores.json')
    assert summary['frozen_sha256'] == start['freeze_sha256'] == sha(out / 'freeze.json')
    assert summary['manifest_sha256'] == raw['manifest_sha256'] == sha(manifest)
    assert summary['paired_scores_sha256'] == sha(out / 'paired-scores.json')
    assert (out / 'freeze.json').stat().st_mtime_ns <= (out / 'evaluation-start.json').stat().st_mtime_ns
    assert (out / 'evaluation-start.json').stat().st_mtime_ns <= manifest.stat().st_mtime_ns
    assert freeze['selection'] == 'step256_only' and start['cuda_hidden'] and raw['decision_cap'] == 96
    updates = [json.loads(line) for line in (out / 'training.jsonl').read_text().splitlines()]
    assert [(u['approach'], u['step']) for u in updates] == [(a, t) for a in APPROACHES[1:] for t in range(1, 257)]
    assert all(math.isfinite(u[k]) for u in updates for k in ('loss', 'gradient_norm'))
    anchors = read_json(manifest)['anchors']
    assert [r['seed'] for r in anchors] == list(range(78300, 78340))
    assert summary['scheduled'] == len(anchors)
    assert summary['status_counts'] == {s: sum(r['status'] == s for r in anchors) for s in STATUS}
    usable = [r for r in anchors if r['status'] == 'usable']
    policies = raw['policies']
    pickups = {}
    for report in summary['summaries']:
        arm = report['approach']
        rows = policies[arm]
        assert report['anchors'] == len(rows) == len(usable)
        outcomes = Counter(r['outcome'] for r in rows)
        assert report['capped'] == outcomes['decision_cap']
        assert report['timeouts'] == outcomes['timeout'] + outcomes['engine_timeout']
        assert report['goals'] == sum(r['tics_to_goal'] is not None for r in rows)
        for anchor, row in zip(usable, rows, strict=True):
            assert (row['seed'], row['driver'], row['start_rgb'], row['start_remaining_tics']) == (
                anchor['seed'], anchor['driver'], anchor['observation_sha256'], anchor['anchor']['remaining_tics'])
            assert row['goal'] == (row['tics_to_goal'] is not None)
            if row['goal']:
                assert 1 <= row['tics_to_goal'] <= row['elapsed_tics'] <= 96 * 4
        pickups[arm] = np.array([int(r['goal']) for r in rows])
    rng = np.random.default_rng(2027)
    groups = [[i for i, r in enumerate(usable) if r['driver'] == driver] for driver in ('scripted', 'uniform')]
    resample = [np.array(g)[rng.integers(0, len(g), (10_000, len(g)))] for g in groups if g]
    for row in summary['comparisons']:
        effect = pickups['recovery'] - pickups[row['comparator']]
        assert row['wins'] == int(np.count_nonzero(effect == 1))
        assert row['losses'] == int(np.count_nonzero(effect == -1))
        assert row['net_pickups'] == int(effect.sum())
        draws = sum(effect[idx].sum(axis=1) for idx in resample) / len(usable)
        np.testing.assert_allclose(np.percentile(draws, [2.5, 97.5]), [row['bootstrap_low'], row['bootstrap_high']])
    primary, secondary = summary['comparisons']
    assert (primary['comparator'], secondary['comparator']) == ('route_only', 'frozen_epoch5')
    assert summary['gate_pass'] == (primary['net_pickups'] > 0 and secondary['net_pickups'] > 0 and primary['bootstrap_low'] > 0)
    print(f'Artifact audit passed: {len(updates)} finite updates, {len(anchors)} scheduled anchors, '
          f'{len(usable)} paired scores per policy; advancement gate={summary["gate_pass"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    audit(parser.parse_args().output)
