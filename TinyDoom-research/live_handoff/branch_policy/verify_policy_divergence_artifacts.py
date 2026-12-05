"""Read back and cross-check the saved CPU policy divergence audit without engine replay."""
import argparse
from collections import Counter
from functools import reduce
from hashlib import sha256
import json
from operator import add
from pathlib import Path

import numpy as np

BASE, ROUTE, RECOVERY = 'frozen_epoch5', 'route_only', 'recovery'
ACTIONS = ('forward', 'turn_left', 'turn_right')


def load(root, name):
    return json.loads((root / name).read_text())


def native(trace):
    result = trace['outcome']
    steps = trace['trace']
    assert len(steps) == result['decisions'] <= 96
    assert result['elapsed_tics'] == steps[-1]['post_tic'] - result['start_tic']
    assert result['outcome'] == (steps[-1]['native_end'] or 'decision_cap')
    # The native scorer left-folds float additions; built-in sum can compensate.
    assert result['raw_return'] == reduce(add, (step['reward'] for step in steps), 0.0)
    assert result['goal'] == (steps[-1]['pickup_tic'] is not None)
    assert result['tics_to_goal'] == (None if not result['goal'] else steps[-1]['pickup_tic'] - result['start_tic'])
    assert [step['decision'] for step in steps] == list(range(len(steps)))
    return steps


def verify(root):
    report = load(root, 'summary.json')
    traces = load(root, 'traces.json')
    label = load(root, 'label-neighbors.json')
    upstream = Path(__file__).resolve().parents[2] / 'results/live-policy-recovery-continuation-v1'
    manifest = load(upstream, 'paired-scores.json')
    arms = (BASE, ROUTE, RECOVERY)
    requested = {(b['seed'], arm) for arm in arms[1:] for b, c in zip(manifest['policies'][BASE],
                 manifest['policies'][arm], strict=True) if b['goal'] != c['goal']}
    rows = {(row['seed'], row['comparator']): row for row in report['records']}
    assert rows.keys() == requested and len(rows) == len(report['records']) == report['pairs']
    assert len({seed for seed, _ in rows}) == report['audited_starts'] == len(traces)
    assert report['usable_starts'] == len(manifest['policies'][BASE])
    assert {str(a['seed']): list(a['pairs']) for a in traces} == report['source_ledger']['pairs_by_seed']
    assert set(report['common_alternative_seeds']) == {a['seed'] for a in traces if a['common_first_alternative']}
    patterns, directions = Counter(), Counter()
    with np.load(root / 'contexts.npz', allow_pickle=False) as contexts:
        assert set(contexts.files) == {f'{seed}_{arm}' for seed, arm in rows}
        for anchor in traces:
            seed = anchor['seed']
            native_steps = {name: native(trace) for name, trace in anchor['natives'].items()}
            for arm, pair in anchor['pairs'].items():
                row = rows[seed, arm]
                d = pair['decision']
                assert d == row['first_disagreement'] and pair['steps_remaining'] + d == 96
                assert native_steps[BASE][:d] == native_steps[arm][:d]
                assert pair['byte_prefix_decisions'] == d + 1
                frames = contexts[f'{seed}_{arm}']
                assert frames.shape == (4, 64, 64, 3) and frames.dtype == np.uint8
                digest = sha256(frames.tobytes()).hexdigest()
                assert digest == pair['context_sha256']
                for controller, donor, goal_delta in [(BASE, arm, 'epoch5_goal_delta'),
                                                       (arm, BASE, 'continuation_goal_delta')]:
                    original = native_steps[controller][d]
                    intervention = native(pair['swaps'][controller])
                    assert original['rgb_sha256'] == digest == intervention[d]['rgb_sha256']
                    assert intervention[:d] == native_steps[controller][:d]
                    assert original['action'] != intervention[d]['action'] == native_steps[donor][d]['action']
                    assert original['action'] == intervention[d]['greedy_action'] == np.argmax(pair['logits'][controller])
                    assert all(step['action'] == step['greedy_action'] for step in intervention[d + 1:])
                    got_goal = pair['swaps'][controller]['outcome']['goal']
                    orig_goal = anchor['natives'][controller]['outcome']['goal']
                    assert row[goal_delta] == int(got_goal) - int(orig_goal)
                directions[arm, row['epoch5_native_goal']] += 1
                patterns[arm, row['epoch5_native_goal'], row['epoch5_goal_delta'], row['continuation_goal_delta']] += 1
                if row['seed'] == 78300 and arm == RECOVERY:
                    assert load(root, 'smoke-traces.json')[0] == anchor
                    with np.load(root / 'smoke-contexts.npz', allow_pickle=False) as smoke:
                        assert np.array_equal(smoke[f'{seed}_{arm}'], frames)
                    print('Repeated fixture:', seed, d, pair['context_sha256'], pair['logits'])
                    for name in (BASE, RECOVERY):
                        print(name, 'native', anchor['natives'][name]['outcome'], pair['native_step'][name])
                        print(name, 'swap', pair['swaps'][name]['outcome'], pair['swaps'][name]['trace'][d])
                repeat = root / 'repeat-78338'
                if seed == 78338 and repeat.exists():
                    assert load(repeat, 'traces.json') == [anchor]
                    with np.load(repeat / 'contexts.npz', allow_pickle=False) as repeated:
                        assert np.array_equal(repeated[f'{seed}_{arm}'], frames)
                    print('Shared failure repeated:', seed, arm, 'index', d, 'context', digest,
                          'native pickup tics', [anchor['natives'][name]['outcome']['tics_to_goal'] for name in (BASE, arm)],
                          'swapped pickup tics', [pair['swaps'][name]['outcome']['tics_to_goal'] for name in (BASE, arm)])
    print('Full-population status:', report['source_ledger']['status_counts'])
    print('Discordance directions (arm, epoch5 goal):', dict(directions))
    print('Effects (arm, epoch5 native goal, epoch5 delta, continuation delta):', dict(patterns))
    print('Shared first alternative:', report['common_alternative_seeds'])
    for row in rows.values():
        print(row['seed'], row['comparator'], row['first_disagreement'], ACTIONS[row['epoch5_action']],
              ACTIONS[row['continuation_action']], row['common_first_alternative'],
              row['epoch5_goal_delta'], row['continuation_goal_delta'])
    print('Label counts:', label['labels'], label['distinct_histories'], len(label['exact_conflicts']))
    print('Label cross-branch closest:', label['cross_branch_neighbors'])
    print('Exact label-conflict examples:', label['exact_conflicts'][:4])
    print('Nearest disagreement neighbors:', min((r['mae_8bit'], key, r['seed'], r['index'], r['action'])
                                                for key, neighbors in label['disagreement_neighbors'].items()
                                                for r in neighbors))
    print('PASS: native outcome arithmetic, fixed subset, prefix and intervention integrity, clean-process parity')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    verify(parser.parse_args().output)
