"""CPU-only benchmark; each short-cap outcome is derived from a native trace."""
import asyncio
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
from tqdm import tqdm

from probe_stall_recovery import ROOT, CHECKPOINT, provenance, Maze, Navigator, privileged_game, read_pose, replay, record, hash_file, hash_bytes
from pixel_policy import load_cpu, callback
from environment import MixedPolicy

OUT = ROOT / 'TinyDoom-research/results/live-policy-native-deadline-v1'
CELLS = tuple(product(('scripted', 'uniform'), (12, 64, 160, 320, 450), (0, 70)))
PLAN = [(78800+i, *CELLS[i % len(CELLS)]) for i in range(100)]
DRIVERS = ('teacher', 'epoch5', 'script')
HORIZONS = ('cap96', 'native')
POLICY = MAZE = None


def initialize():
    global POLICY, MAZE
    worker_directory = OUT / f'worker-{os.getpid()}'
    worker_directory.mkdir()
    os.chdir(worker_directory)
    POLICY = callback(load_cpu(CHECKPOINT))
    scout = privileged_game(PLAN[0][0])
    try:
        MAZE = Maze(scout.get_state())
    finally:
        scout.close()


def drive(row, name):
    chooser = Navigator(MAZE) if name == 'teacher' else None
    script = MixedPolicy(np.random.default_rng(row['seed'] + 100000)) if name == 'script' else None
    with replay(row, OUT/'fixtures') as game:
        start = game.tic
        start_state = (start, game.remaining, hash_bytes(game.history().tobytes()), list(read_pose(game.game)))
        reward = 0.0
        actions, relative_tics = [], []
        pickup_decision = None
        while not game.end:
            if name == 'teacher':
                action = chooser.choose(read_pose(game.game))
            elif name == 'epoch5':
                action = POLICY(game.history())
            else:
                action = script.next_action()
            reward += game.step(action)
            actions.append(action)
            relative_tics.append(game.tic-start)
            if game.goal_tic is not None and pickup_decision is None:
                pickup_decision = len(actions)
            if not game.end and script is not None and game.motion == 'wall_blocked':
                script.blocked()
            assert len(actions) <= 525
        pickup_tic = game.goal_tic
        if pickup_decision is not None:
            previous = relative_tics[pickup_decision-2] if pickup_decision > 1 else 0
            assert previous < pickup_tic-start <= relative_tics[pickup_decision-1]
        return dict(start_state=start_state, first_pickup_tic=pickup_tic,
                    first_pickup_tics_from_takeover=None if pickup_tic is None else pickup_tic-start,
                    pickup_decision=pickup_decision, native_outcome=game.end, elapsed_tics=game.tic-start,
                    raw_return=reward, actions=actions, action_end_tics_from_takeover=relative_tics)


def collect_and_score(args):
    row = record(OUT/'fixtures', *args)
    if row['status'] == 'replay_mismatch':
        raise ValueError(f"Replay mismatch: {row['seed']}")
    runs = {name: drive(row, name) for name in DRIVERS} if row['status']=='usable' else {}
    if runs:
        assert all(r['start_state'] == runs['teacher']['start_state'] for r in runs.values())
        if row['seed'] == PLAN[0][0]:
            assert all(drive(row, name) == runs[name] for name in DRIVERS)
    return dict(fixture=row, runs=runs)


def success(run, horizon):
    step = run['pickup_decision']
    return step is not None and (horizon=='native' or step<=96)


def stratum(episode):
    tics = episode['fixture']['anchor']['remaining_tics']
    time_bin = '1–384' if tics<=384 else '385–1050' if tics<=1050 else '>1050'
    return time_bin, 'idle70' if episode['fixture']['idle_decisions'] else 'no_idle'


def summarize(group, episodes, horizon):
    teacher, epoch5, script = ([success(ep['runs'][name], horizon) for ep in episodes] for name in DRIVERS)
    contingency = Counter(zip(teacher, epoch5, strict=True))
    return dict(group=group, horizon=horizon, usable=len(episodes), teacher_goals=sum(teacher), epoch5_goals=sum(epoch5),
                script_goals=sum(script), teacher_only=contingency[True,False], epoch5_only=contingency[False,True],
                both=contingency[True,True], neither=contingency[False,False])


async def main():
    freeze = provenance(PLAN)
    freeze.update(native_limit='native engine termination, no controller sees artificial time cap',
                  short_endpoint='pickup during first 96 post-handoff decisions from the same native trace',
                  sources={name:hash_file(Path(__file__).with_name(name)) for name in
                           (Path(__file__).name, 'probe_stall_recovery.py', 'pixel_policy.py', 'route_teacher.py')},
                  controllers={'teacher':'geometry Navigator using privileged pose, fresh at release',
                               'epoch5':'frozen greedy four-frame policy', 'script':'MixedPolicy, RNG seed+100000 and engine blocked-motion feedback'},
                  time_bins=[384,1050], example_selection='earliest seed per time-by-idle stratum and horizon with neither pickup')
    (OUT/'fixtures').mkdir(parents=True, exist_ok=False)
    (OUT/'freeze.json').write_text(json.dumps(freeze, indent=2)+'\n')
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn'), initializer=initialize) as pool:
        episodes = list(tqdm(pool.map(collect_and_score, PLAN), total=len(PLAN), desc='Frozen three-controller starts'))
    status = dict(Counter(ep['fixture']['status'] for ep in episodes))
    ready = [ep for ep in episodes if ep['runs']]
    groups = {'all': ready}
    for time_bin, idle in sorted({stratum(ep) for ep in ready}):
        groups[f'{time_bin} tics | {idle}'] = [ep for ep in ready if stratum(ep)==(time_bin,idle)]
    rows = [summarize(group, items, horizon) for group,items in groups.items() for horizon in HORIZONS]
    assert all(sum(r[k] for k in ('teacher_only','epoch5_only','both','neither'))==r['usable'] for r in rows)
    examples = []
    for group, items in groups.items():
        if group=='all':
            continue
        for horizon in HORIZONS:
            missing = next((ep for ep in items if not any(success(ep['runs'][name], horizon) for name in DRIVERS[:2])), None)
            if missing:
                examples.append(dict(group=group,horizon=horizon,seed=missing['fixture']['seed'],
                                     remaining=missing['fixture']['anchor']['remaining_tics'],
                                     outcomes={name:{k:r[k] for k in ('native_outcome','pickup_decision','elapsed_tics')} for name,r in missing['runs'].items()}))
    payload = dict(status=status, rows=rows, failure_examples=examples, episodes=episodes)
    path = OUT/'results.json'
    path.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    assert json.loads(path.read_text())['rows']==rows
    print(json.dumps(dict(status=status,rows=rows,failure_examples=examples)), flush=True)
    import qualia
    table = qualia.table('tinydoom-native-deadline-v1', title='Paired pickup outcomes at two handoff deadlines')
    print(await table.write(rows, row_ids=[f"{r['group']}:{r['horizon']}" for r in rows]), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
