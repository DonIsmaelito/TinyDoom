"""Measure which first moves preserve pickups under an identical teacher rule."""
import argparse
import asyncio
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import qualia
from tqdm import tqdm

import pilot_matched_supervision as pilot
from smoke_memory_training import DEFAULT, hash_bytes, hash_file, write_json

OUT = DEFAULT.with_name('live-policy-teacher-action-sets-v1')
ACTIONS = (0, 1, 2)
NEAR_TICS = 32


def anchor(game):
    return dict(tic=game.tic, remaining=game.remaining,
                rgb_sha256=hash_bytes(game.history().tobytes()), pose=list(pilot.read_pose(game.game)))


def advance_visit(game, visit):
    for action in visit['actions']:
        game.step(action)
    assert pilot.phase_end(game) == 'live' and game.tic == visit['tic'] and game.remaining == visit['remaining']


def compare_first_choices(row, fixtures, visit):
    with pilot.replay(row, fixtures) as game:
        advance_visit(game, visit)
        state = anchor(game)
        teacher = pilot.Navigator(pilot.MAZE).choose(state['pose'])
        learner = pilot.POLICY(game.history())
    assert teacher in ACTIONS and learner in ACTIONS
    return state, int(teacher), int(learner)


def run_branch(row, fixtures, visit, expected, first_action):
    with pilot.replay(row, fixtures) as game:
        advance_visit(game, visit)
        assert anchor(game) == expected
        start = game.tic
        teacher = pilot.Navigator(pilot.MAZE)
        actions, ends = [], []
        pickup_decision = None
        first_pose, first_motion = None, None
        while not game.end:
            action = first_action if not actions else teacher.choose(pilot.read_pose(game.game))
            actions.append(int(action))
            game.step(int(action))
            ends.append(game.tic-start)
            if len(actions) == 1:
                first_motion = game.motion if not game.end else game.end
                if not game.end:
                    first_pose = list(pilot.read_pose(game.game))
            if pickup_decision is None and game.goal_tic is not None:
                pickup_decision = len(actions)
            assert len(actions) <= 525
        pickup = None if game.goal_tic is None else game.goal_tic-start
        assert pickup is None or pickup_decision == int(np.searchsorted(ends, pickup))+1
        return dict(action=first_action, outcome=game.end, pickup_tics=pickup, pickup_decision=pickup_decision,
                    action_end_tics=ends, actions=actions, first_pose=first_pose, first_motion=first_motion)


def collect(job):
    directory, (seed, driver, release, idle, age) = job
    row = pilot.record(directory,seed,driver,release,idle)
    assert row['status'] != 'replay_mismatch'
    result = dict(fixture=row, age=age, visit=None, branches=[])
    if row['status'] != 'usable':
        return result
    visit = pilot.visits(row,directory,'learner',age)
    result['visit'] = visit
    if visit['status'] != 'live':
        return result
    common, teacher, learner = compare_first_choices(row,directory,visit)
    branches = [run_branch(row,directory,visit,common,action) for action in ACTIONS]
    assert [r['actions'][0] for r in branches] == list(ACTIONS)
    result.update(anchor=common, teacher_action=teacher, learner_action=learner, branches=branches)
    return result


def successes(episode, horizon):
    return {r['action']:r['pickup_tics'] for r in episode['branches'] if r['pickup_tics'] is not None
            and (horizon == 'native' or r['pickup_decision'] <= 96)}


def group_counts(name, episodes, horizon):
    k = Counter()
    delays = []
    for e in episodes:
        good = successes(e,horizon)
        teacher, learner = e['teacher_action'], e['learner_action']
        k[f'{len(good)}_successes'] += 1
        k['disagree'] += teacher != learner
        k['teacher_success'] += teacher in good
        k['learner_success'] += learner in good
        k['teacher_miss_recoverable'] += bool(good) and teacher not in good
        k['learner_miss_recoverable'] += bool(good) and learner not in good
        if good:
            fastest = min(good.values())
            k['multiple_within_32_tics'] += sum(v-fastest <= NEAR_TICS for v in good.values()) >= 2
            k['teacher_slower_than_32_tics'] += teacher in good and good[teacher]-fastest > NEAR_TICS
            if teacher in good:
                delays.append(good[teacher]-fastest)
    return dict(group=name,horizon=horizon,n=len(episodes),none=k['0_successes'],one=k['1_successes'],
                two=k['2_successes'],three=k['3_successes'], teacher_success=k['teacher_success'],
                learner_success=k['learner_success'], teacher_miss_recoverable=k['teacher_miss_recoverable'],
                learner_miss_recoverable=k['learner_miss_recoverable'],
                multiple_within_32_tics=k['multiple_within_32_tics'], teacher_slower_than_32_tics=k['teacher_slower_than_32_tics'],
                teacher_learner_action_disagreement=k['disagree'], teacher_delay_total_tics=sum(delays))


def group_rows(episodes):
    ok = [e for e in episodes if e['branches']]
    groups = [('all',ok),('gt384',[e for e in ok if e['anchor']['remaining']>384])]
    for lo,hi in ((1,384),(385,1050),(1051,2100)):
        for idle in (0,70):
            groups.append((f'{lo}-{hi}:idle{idle}',[e for e in ok if lo<=e['anchor']['remaining']<=hi
                                                 and e['fixture']['idle_decisions']==idle]))
    return [group_counts(name,records,horizon) for name,records in groups for horizon in ('native','cap96')]


def record_status(e):
    if e['fixture']['status'] != 'usable':
        return e['fixture']['status']
    if e['branches']:
        return 'eligible_probe'
    return f"learner_before_probe:{e['visit']['status']}"


async def main(output, workers, smoke):
    schedule = pilot.plan(85200,3)
    earlier = json.loads((pilot.OUT/'freeze.json').read_text())
    source = json.loads((DEFAULT/'freeze.json').read_text())
    ids = [r[0] for r in [*schedule,*earlier['training_schedule'],*earlier['reserved_development_schedule'],
                          *source['training_schedule'],*source['development_schedule']]]
    assert len(ids) == len(set(ids))
    selected = [earlier['training_schedule'][i] for i in (0,10)] if smoke else schedule
    pins = pilot.provenance(selected)
    output.mkdir(parents=True,exist_ok=False)
    fixtures = output/'fixtures'
    fixtures.mkdir()
    write_json(output/'freeze.json',dict(schedule=selected,continuation='fresh Navigator after each first move',
                                        horizons=['native','cap96 from native trace'],near_best_tics=NEAR_TICS,
                                        probe='frozen epoch 5 plays 8, 24 or 48 decisions after synthetic takeover',
                                        source_sha256=hash_file(Path(__file__)),pilot_source_sha256=hash_file(Path(pilot.__file__)),
                                        provenance=pins))
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn'),initializer=pilot.initialize,
                             initargs=(output,selected[0][0])) as pool:
        episodes = list(tqdm(pool.map(collect,[(fixtures,r) for r in selected]),total=len(selected),desc='Three first moves per learner view'))
    assert [e['fixture']['seed'] for e in episodes] == [r[0] for r in selected]
    statuses = dict(Counter(record_status(e) for e in episodes))
    rows = group_rows(episodes)
    write_json(output/'outcomes.json',dict(status=statuses,rows=rows,episodes=episodes))
    print(json.dumps(dict(status=statuses,core=rows[:4]),indent=2),flush=True)
    if not smoke:
        table = qualia.table('tinydoom-teacher-action-sets-v1',title='Successful first-move sets with fixed teacher continuation')
        print(await table.write(rows,row_ids=[f"{r['group']}:{r['horizon']}" for r in rows]),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    asyncio.run(main(OUT.with_name(OUT.name+'-smoke') if args.smoke else OUT,args.workers,args.smoke))
