"""Independently reconcile paired counts and repeat two frozen native traces."""
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

import numpy as np

import score_memory_pair as scorer
from train_memory_pair import OUT, hash_file


def outcome(trace, anchor, horizon):
    ticks = trace['action_end_tics']
    assert len(ticks) == len(trace['actions']) and ticks[-1] == trace['elapsed_tics']
    assert ticks[-1] <= anchor['remaining_tics']
    assert all(a in (0, 1, 2) for a in trace['actions'])
    assert all(0 < stop - start <= 4 for start, stop in zip([0, *ticks[:-1]], ticks, strict=True))
    if trace['first_pickup_tic'] is None:
        assert trace['pickup_decision'] is None
        return False
    relative = trace['first_pickup_tic'] - anchor['episode_tic']
    decision = int(np.searchsorted(ticks, relative)) + 1
    assert 0 < relative <= ticks[-1] and trace['pickup_decision'] == decision
    return horizon == 'native' or decision <= 96


def trial_rows(data, group):
    usable = [ep for ep in data['episodes'] if ep['runs']]
    if group == 'all':
        return usable
    if group == 'gt384':
        return [e for e in usable if e['fixture']['anchor']['remaining_tics'] > 384]
    limits, delay = group.split(':idle')
    lo, hi = map(int, limits.split('-'))
    return [e for e in usable if lo <= e['fixture']['anchor']['remaining_tics'] <= hi
            and e['fixture']['idle_decisions'] == int(delay)]


def main():
    dev = OUT/'development'
    data = json.loads((dev/'outcomes.json').read_text())
    plan = json.loads((dev/'evaluation-freeze.json').read_text())
    assert hash_file(OUT/'final-checkpoints.json') == plan['checkpoint_manifest_sha256']
    keys = ('seed', 'driver', 'planned_release_limit', 'idle_decisions')
    assert [[episode['fixture'][key] for key in keys] for episode in data['episodes']] == plan['schedule']
    assert Counter(episode['fixture']['status'] for episode in data['episodes']) == data['status']
    for row in data['rows']:
        runs = trial_rows(data, row['group'])
        assert len(runs) == row['usable']
        k = row['seed']
        keys = (f'four-{k}', f'continuous-{k}', f'reset-{k}', 'epoch5')
        counts = Counter(tuple(outcome(e['runs'][name], e['fixture']['anchor'], row['horizon'])
                               for name in keys) for e in runs)
        for i, name in enumerate(('four', 'continuous', 'reset', 'epoch5')):
            assert row[name] == sum(n for result,n in counts.items() if result[i])
        for name, pair in [('four_only',(True,False)),('continuous_only',(False,True)),
                           ('both',(True,True)),('neither',(False,False))]:
            assert row[name] == sum(n for result,n in counts.items() if result[:2] == pair)
        assert abs(row['gain'] - (row['continuous']-row['four'])/row['usable']) < 1e-12
    initial = Path.cwd()
    with tempfile.TemporaryDirectory(prefix='tinydoom-memory-verify-') as temp:
        try:
            scorer.initialize(Path(temp), OUT, plan['checkpoints'])
            for idle in (0,70):
                episode = next(ep for ep in data['episodes'] if ep['runs'] and ep['fixture']['idle_decisions']==idle)
                row = episode['fixture']
                prefix = scorer.prefix_rgb(row, dev/'fixtures')
                for name, recorded in episode['runs'].items():
                    reproduced = scorer.drive(row, dev/'fixtures', name, prefix)
                    assert {k:v for k,v in reproduced.items() if k != 'latency_seconds'} == {
                        k:v for k,v in recorded.items() if k != 'latency_seconds'}
                print(f"Seed {row['seed']} (idle {idle}): all scored native traces match exactly excluding latency.", flush=True)
        finally:
            os.chdir(initial)
    print('Verified status and paired denominators:', data['status'], len(data['rows']), 'summary rows')


if __name__ == '__main__':
    main()
