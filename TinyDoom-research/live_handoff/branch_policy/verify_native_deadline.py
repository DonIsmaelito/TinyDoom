"""Reconcile the frozen benchmark and optionally reproduce named failures."""
import argparse
from collections import Counter
import json

import benchmark_native_deadline as benchmark
from pixel_policy import callback, load_cpu


def main(seeds):
    data = json.loads((benchmark.OUT/'results.json').read_text())
    freeze = json.loads((benchmark.OUT/'freeze.json').read_text())
    episodes = data['episodes']
    keys = ('seed', 'driver', 'planned_release_limit', 'idle_decisions')
    assert [[ep['fixture'][k] for k in keys] for ep in episodes] == freeze['schedule']
    assert dict(Counter(ep['fixture']['status'] for ep in episodes)) == data['status']
    counts = Counter()
    cases = {}
    for ep in episodes:
        if not ep['runs']:
            continue
        row = ep['fixture']
        tics = row['anchor']['remaining_tics']
        group = ('1–384' if tics <= 384 else '385–1050' if tics <= 1050 else '>1050', bool(row['idle_decisions']))
        for name, run in ep['runs'].items():
            assert run['elapsed_tics'] <= tics and run['native_outcome'] in ('goal', 'engine_timeout', 'other_terminal')
            end_tics = run['action_end_tics_from_takeover']
            assert len(end_tics) == len(run['actions']) and end_tics[-1] == run['elapsed_tics']
            pickup = run['first_pickup_tics_from_takeover']
            if pickup is not None:
                assert run['first_pickup_tic'] == run['start_state'][0] + pickup
                assert run['pickup_decision'] == next(i for i,t in enumerate(end_tics, 1) if t >= pickup)
            else:
                assert run['pickup_decision'] is None and run['first_pickup_tic'] is None
        for horizon in ('cap96', 'native'):
            outcomes = {name:run['pickup_decision'] is not None and (horizon=='native' or run['pickup_decision']<=96)
                        for name,run in ep['runs'].items()}
            paired = (outcomes['teacher'], outcomes['epoch5'])
            counts[horizon,paired] += 1
            if not outcomes['epoch5']:
                cases.setdefault((horizon, group, outcomes['teacher']), row['seed'])
    for row in data['rows']:
        if row['group']=='all':
            for name,key in [('teacher_only',(True,False)), ('epoch5_only',(False,True)), ('both',(True,True)), ('neither',(False,False))]:
                assert row[name] == counts[row['horizon'],key]
    print('Verified denominators:', data['status'])
    print('First epoch-5 failure by horizon, time/idle and teacher pickup:', cases)
    if seeds:
        benchmark.POLICY = callback(load_cpu(benchmark.CHECKPOINT))
        scout = benchmark.privileged_game(benchmark.PLAN[0][0])
        try:
            benchmark.MAZE = benchmark.Maze(scout.get_state())
        finally:
            scout.close()
        for seed in seeds:
            (ep,) = [e for e in episodes if e['fixture']['seed']==seed and e['runs']]
            for name, expected in ep['runs'].items():
                # JSON serializes tuple start state as a list.
                observed = json.loads(json.dumps(benchmark.drive(ep['fixture'], name)))
                assert observed == expected, (seed,name)
            print(f'{seed}: all native actions, pickup times and outcomes reproduce')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seeds', type=int, nargs='*')
    main(parser.parse_args().seeds)
