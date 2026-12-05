"""Reconcile saved action sets and independently replay idle/no-idle probes."""
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

from diagnose_teacher_action_sets import ACTIONS, OUT, pilot, record_status, run_branch


def includes(row, episode):
    if not episode['branches']:
        return False
    remaining = episode['anchor']['remaining']
    group = row['group']
    if group == 'all':
        return True
    if group == 'gt384':
        return remaining > 384
    bounds, idle = group.split(':idle')
    low, high = map(int,bounds.split('-'))
    return low <= remaining <= high and int(idle) == episode['fixture']['idle_decisions']


def main():
    freeze = json.loads((OUT/'freeze.json').read_text())
    results = json.loads((OUT/'outcomes.json').read_text())
    assert [[ep['fixture'][key] for key in ('seed','driver','planned_release_limit','idle_decisions')] + [ep['age']]
            for ep in results['episodes']] == freeze['schedule']
    assert Counter(map(record_status,results['episodes'])) == results['status']
    for row in results['rows']:
        observations = Counter()
        total = 0
        for ep in results['episodes']:
            if not includes(row,ep):
                continue
            total += 1
            times = {}
            assert [b['action'] for b in ep['branches']] == list(ACTIONS)
            for branch in ep['branches']:
                ends = branch['action_end_tics']
                assert ends[-1] <= ep['anchor']['remaining'] and len(ends) == len(branch['actions'])
                assert all(0 < b-a <= 4 for a,b in zip([0,*ends[:-1]],ends,strict=True))
                tic = branch['pickup_tics']
                if tic is None:
                    assert branch['pickup_decision'] is None
                    continue
                index = next(i for i,end in enumerate(ends,1) if end >= tic)
                assert 0 < tic <= ends[-1] and index == branch['pickup_decision']
                if row['horizon']=='native' or index <= 96:
                    times[branch['action']] = tic
            observations[('none','one','two','three')[len(times)]] += 1
            for arm in ('teacher','learner'):
                success = ep[f'{arm}_action'] in times
                observations[f'{arm}_success'] += success
                observations[f'{arm}_miss_recoverable'] += bool(times) and not success
            if times:
                observations['multiple_within_32_tics'] += sorted(times.values())[0] + 32 >= sorted(times.values())[1] if len(times)>1 else False
        assert row['n'] == total
        assert all(row[key] == observations[key] for key in ('none','one','two','three','teacher_success','learner_success',
                   'teacher_miss_recoverable','learner_miss_recoverable','multiple_within_32_tics'))
    original = Path.cwd()
    with tempfile.TemporaryDirectory(prefix='verify-teacher-actions-') as temporary:
        try:
            pilot.initialize(Path(temporary),freeze['schedule'][0][0])
            for idle in (0,70):
                e = next(e for e in results['episodes'] if e['branches'] and e['fixture']['idle_decisions']==idle)
                replayed = [run_branch(e['fixture'],OUT/'fixtures',e['visit'],e['anchor'],action) for action in ACTIONS]
                assert replayed == e['branches']
                print(f"Seed {e['fixture']['seed']}: all three native replays reproduced.")
        finally:
            os.chdir(original)
    print('Verified scheduled outcomes and fork counts:',results['status'])


if __name__ == '__main__':
    main()
