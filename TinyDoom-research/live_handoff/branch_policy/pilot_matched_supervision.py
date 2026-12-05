"""Collect paired route-visited and epoch-5-visited labels without training."""
import argparse
import asyncio
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import qualia
from tqdm import tqdm

from benchmark_native_deadline import CELLS, CHECKPOINT, ROOT, Maze, Navigator, privileged_game, read_pose, record, replay, provenance
from pixel_policy import callback, load_cpu
from smoke_memory_training import DEFAULT, hash_file, write_json

OUT = DEFAULT.with_name('live-policy-supervision-pilot-v1')
AGE = (8, 24, 48)
LABEL_CAP = 24
ARMS = ('route', 'learner')
MAZE = POLICY = None
GATE = dict(minimum_pairs=32, minimum_labels_per_arm=512,
            minimum_distinct_anchor_history_fraction=0.20, require_all_actions_per_driver=True)


def plan(first, repetitions):
    return [(first+repeat*len(CELLS)+i, *cell, AGE[repeat % len(AGE)])
            for repeat in range(repetitions) for i, cell in enumerate(CELLS)]


def initialize(output, seed):
    global MAZE, POLICY
    scratch = output/'workers'/str(os.getpid())
    scratch.mkdir(parents=True)
    os.chdir(scratch)
    POLICY = callback(load_cpu(CHECKPOINT))
    scout = privileged_game(seed)
    try:
        MAZE = Maze(scout.get_state())
    finally:
        scout.close()


def phase_end(game):
    return 'goal' if game.goal_tic is not None else (game.end or 'live')


def visits(row, fixtures, arm, age):
    with replay(row, fixtures) as game:
        navigator = Navigator(MAZE)
        actions = []
        for _ in range(age):
            if phase_end(game) != 'live':
                break
            action = navigator.choose(read_pose(game.game)) if arm == 'route' else POLICY(game.history())
            actions.append(action)
            game.step(action)
        return dict(actions=actions, status=phase_end(game), tic=game.tic, remaining=game.remaining)


def label(row, fixtures, visit):
    histories, actions, tics = [], [], []
    with replay(row, fixtures) as game:
        for action in visit['actions']:
            game.step(action)
        assert phase_end(game) == 'live' and game.tic == visit['tic']
        anchor = game.history()
        teacher = Navigator(MAZE)
        for _ in range(LABEL_CAP):
            if phase_end(game) != 'live':
                break
            histories.append(game.history())
            tics.append(game.tic)
            action = teacher.choose(read_pose(game.game))
            actions.append(action)
            game.step(action)
        end = dict(status=phase_end(game), first_pickup_tic=game.goal_tic)
    labels = np.asarray(actions, dtype=np.int64)
    assert len(labels) and np.isin(labels, [0, 1, 2]).all()
    return anchor, np.stack(histories), labels, np.asarray(tics), end


def validate_saved(row, fixtures, visit, expected, targets, tics):
    with replay(row, fixtures) as game:
        for action in visit['actions']:
            game.step(action)
        for rgb, target, tic in zip(expected, targets, tics, strict=True):
            assert phase_end(game) == 'live' and game.tic == tic
            np.testing.assert_array_equal(game.history(), rgb)
            game.step(int(target))


def collect(job):
    output, (seed, driver, release, idle, age) = job
    fixtures = output/'fixtures'
    row = record(fixtures, seed, driver, release, idle)
    if row['status'] == 'replay_mismatch':
        raise RuntimeError(f"Replay mismatch for {seed}")
    result = dict(fixture=row, age=age, paired=False)
    if row['status'] != 'usable':
        return result
    state = {arm: visits(row, fixtures, arm, age) for arm in ARMS}
    result['visits'] = state
    if any(item['status'] != 'live' for item in state.values()):
        return result
    assert state['route']['tic'] == state['learner']['tic'] and state['route']['remaining'] == state['learner']['remaining']
    data = {arm:label(row, fixtures, state[arm]) for arm in ARMS}
    n = min(len(values[2]) for values in data.values())
    path = output/'pairs'/f'{seed}.npz'
    np.savez_compressed(path, **{f'{arm}_{name}':data[arm][i][:n] for arm in ARMS
                                for i,name in ((1,'rgb'),(2,'target'),(3,'tic'))})
    counts = {}
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['route_tic'], archive['learner_tic'])
        for arm in ARMS:
            rgb, target, tics = (archive[f'{arm}_{key}'] for key in ('rgb', 'target', 'tic'))
            assert rgb.shape == (n,4,64,64,3) and rgb.dtype == np.uint8
            validate_saved(row, fixtures, state[arm], rgb, target, tics)
            counts[arm] = np.bincount(target, minlength=3).tolist()
        unequal = int(np.any(archive['route_rgb'] != archive['learner_rgb'], axis=(1,2,3,4)).sum())
        different_targets = int((archive['route_target'] != archive['learner_target']).sum())
    result.update(paired=True, matched_labels=n, path=str(path.relative_to(output)), sha256=hash_file(path),
                  different_anchor=not np.array_equal(data['route'][0], data['learner'][0]),
                  different_histories=unequal, different_targets=different_targets, action_counts=counts,
                  tails={arm:dict(available_labels=len(data[arm][2]), **data[arm][-1]) for arm in ARMS})
    return result


def summarize(group, rows):
    valid = [r for r in rows if r['paired']]
    status = Counter(r['fixture']['status'] for r in rows)
    early = Counter(tuple(r['visits'][arm]['status'] != 'live' for arm in ARMS)
                    for r in rows if 'visits' in r)
    pickup = Counter((arm, r['visits'][arm]['status']) for r in rows if 'visits' in r for arm in ARMS)
    totals = dict(group=group, scheduled=len(rows), handoffs=status['usable'], pairs=len(valid),
                  before_release=status['terminal_before_release'], during_idle=status['terminal_during_delay'],
                  early_route_only=early[True, False], early_learner_only=early[False, True], early_both=early[True, True],
                  route_pickup_before_probe=pickup['route','goal'], learner_pickup_before_probe=pickup['learner','goal'],
                  matched_labels_per_arm=sum(r['matched_labels'] for r in valid),
                  distinct_anchors=sum(r['different_anchor'] for r in valid),
                  distinct_histories=sum(r['different_histories'] for r in valid),
                  differing_target_positions=sum(r['different_targets'] for r in valid))
    for arm in ARMS:
        totals[f'{arm}_labels_before_matching'] = sum(r['tails'][arm]['available_labels'] for r in valid)
        totals[f'{arm}_pickup_during_label_window'] = sum(r['tails'][arm]['status']=='goal' for r in valid)
        totals.update({f'{arm}_action_{i}':sum(r['action_counts'][arm][i] for r in valid) for i in range(3)})
    return totals


async def main(output, workers, smoke):
    training = plan(83200, 3)
    development = [list(r[:4]) for r in plan(84200, 5)]
    old = json.loads((DEFAULT/'freeze.json').read_text())
    ids = [r[0] for r in [*training, *development, *old['training_schedule'], *old['development_schedule']]]
    assert len(ids) == len(set(ids))
    selected = [(*old['training_schedule'][i], AGE[0]) for i in (0,11)] if smoke else training
    source = provenance(selected)
    output.mkdir(parents=True, exist_ok=False)
    (output/'fixtures').mkdir()
    (output/'pairs').mkdir()
    write_json(output/'freeze.json', dict(smoke=smoke, training_schedule=selected, reserved_development_schedule=development,
                                        native_visit_ages=AGE, label_cap=LABEL_CAP, gate=GATE, provenance=source,
                                        collector_sha256=hash_file(Path(__file__))))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn'), initializer=initialize,
                             initargs=(output, selected[0][0])) as pool:
        episodes = list(tqdm(pool.map(collect, [(output, r) for r in selected]), total=len(selected), desc='Matched teacher labels'))
    assert [ep['fixture']['seed'] for ep in episodes] == [r[0] for r in selected]
    groups = [summarize('all', episodes)]
    groups += [summarize(driver, [r for r in episodes if r['fixture']['driver']==driver]) for driver in ('scripted','uniform')]
    groups += [summarize(f'age{age}', [r for r in episodes if r['age']==age]) for age in AGE]
    all_rows = groups[0]
    passed = (all_rows['pairs'] >= GATE['minimum_pairs'] and all_rows['matched_labels_per_arm'] >= GATE['minimum_labels_per_arm']
              and all_rows['distinct_anchors'] >= GATE['minimum_distinct_anchor_history_fraction'] * all_rows['pairs']
              and all(r[f'{arm}_action_{i}'] > 0 for r in groups[1:3] for arm in ARMS for i in range(3)))
    write_json(output/'pilot.json', dict(gate_passed=passed, coverage=groups, episodes=episodes))
    print(json.dumps(dict(gate_passed=passed, coverage=groups), indent=2), flush=True)
    if not smoke:
        table = qualia.table('tinydoom-matched-supervision-pilot-v1', title='Matched teacher supervision by visit source')
        print(await table.write(groups, row_ids=[r['group'] for r in groups]), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    output = args.output or (OUT.with_name(OUT.name+'-smoke') if args.smoke else OUT)
    asyncio.run(main(output.resolve(), args.workers, args.smoke))
