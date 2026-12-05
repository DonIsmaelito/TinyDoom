"""Measure time lost to waiting separately from continuing the frozen learner."""
import argparse
import asyncio
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import os
import tempfile

import numpy as np
import qualia
from tqdm import tqdm

from diagnose_teacher_action_sets import OUT as FIRST_MOVES, anchor, advance_visit, pilot
from smoke_memory_training import DEFAULT, hash_file, write_json
from score_memory_pair import paired_interval
from environment import IDLE

OUT = DEFAULT.with_name('live-policy-learner-delay-v1')
DELAYS = (4, 12, 24)
ARMS = ('idle','learner')


def branch(row, fixtures, visit, expected, arm, delay):
    with pilot.replay(row, fixtures) as game:
        advance_visit(game, visit)
        assert anchor(game) == expected
        start = game.tic
        actions, ends = [], []
        first_decision = None
        for _ in range(delay):
            if pilot.phase_end(game) != 'live':
                break
            action = -1 if arm == 'idle' else int(pilot.POLICY(game.history()))
            game.advance(IDLE) if action == -1 else game.step(action)
            actions.append(action)
            ends.append(game.tic-start)
            if game.goal_tic is not None:
                first_decision = len(actions)
        delay_status = pilot.phase_end(game)
        elapsed = game.tic-start
        takeover = anchor(game) if delay_status == 'live' else None
        navigator = pilot.Navigator(pilot.MAZE)
        while not game.end:
            action = int(navigator.choose(pilot.read_pose(game.game)))
            game.step(action)
            actions.append(action)
            ends.append(game.tic-start)
            if game.goal_tic is not None and first_decision is None:
                first_decision = len(actions)
            assert len(actions) <= 525
        pickup = None if game.goal_tic is None else game.goal_tic-start
        assert pickup is None or first_decision == int(np.searchsorted(ends,pickup))+1
        return dict(delay_status=delay_status, delay_elapsed_tics=elapsed, takeover=takeover,
                    first_pickup_tics=pickup, pickup_decision=first_decision, outcome=game.end,
                    actions=actions, action_end_tics=ends)


def collect(job):
    fixtures,(seed,driver,release,idle,age) = job
    row = pilot.record(fixtures,seed,driver,release,idle)
    assert row['status'] != 'replay_mismatch'
    ep = dict(fixture=row, age=age, visit=None, runs={})
    if row['status'] != 'usable':
        return ep
    visit = pilot.visits(row,fixtures,'learner',age)
    ep['visit'] = visit
    if visit['status'] != 'live':
        return ep
    with pilot.replay(row,fixtures) as game:
        advance_visit(game,visit)
        expected = anchor(game)
    runs = {'immediate':branch(row,fixtures,visit,expected,'immediate',0)}
    for delay in DELAYS:
        for arm in ARMS:
            runs[f'{arm}-{delay}'] = branch(row,fixtures,visit,expected,arm,delay)
        left,right = (runs[f'{arm}-{delay}'] for arm in ARMS)
        if left['takeover'] is not None and right['takeover'] is not None:
            assert left['delay_elapsed_tics'] == right['delay_elapsed_tics'] == 4*delay
            assert left['takeover']['remaining'] == right['takeover']['remaining']
    ep.update(anchor=expected,runs=runs)
    return ep


def deadline(trace, horizon):
    step = trace['pickup_decision']
    return step is not None and (horizon=='native' or step<=96)


def summarize(group, episodes, delay, horizon):
    keys = ['immediate',f'idle-{delay}',f'learner-{delay}']
    immediate,idle,learner = (np.array([deadline(e['runs'][k],horizon) for e in episodes],dtype=bool) for k in keys)
    def capped(e,k):
        r = e['runs'][k]
        cap = min(e['anchor']['remaining'],384) if horizon=='cap96' else e['anchor']['remaining']
        return r['first_pickup_tics'] if deadline(r,horizon) else cap
    movement = learner.astype(int)-idle
    time = idle.astype(int)-immediate
    llo,lhi = paired_interval(episodes,movement)
    tlo,thi = paired_interval(episodes,time)
    both = learner & idle
    paired_tics = [e['runs'][keys[2]]['first_pickup_tics']-e['runs'][keys[1]]['first_pickup_tics']
                   for e,yes in zip(episodes,both,strict=True) if yes]
    result = dict(group=group,horizon=horizon,delay=delay,n=len(episodes),
                  immediate_pickups=int(immediate.sum()),idle_pickups=int(idle.sum()),learner_pickups=int(learner.sum()),
                  learner_only=int((learner & ~idle).sum()),idle_only=int((idle & ~learner).sum()),
                  both=int(both.sum()),neither=int((~learner & ~idle).sum()),
                  idle_only_vs_immediate=int((idle & ~immediate).sum()),immediate_only_vs_idle=int((immediate & ~idle).sum()),
                  movement_gain=float(movement.mean()),movement_ci_low=llo,movement_ci_high=lhi,
                  idle_gain=float(time.mean()),idle_ci_low=tlo,idle_ci_high=thi,
                  mean_capped_movement_tics=float(np.mean([capped(e,keys[2])-capped(e,keys[1]) for e in episodes])),
                  mean_capped_idle_tics=float(np.mean([capped(e,keys[1])-capped(e,keys[0]) for e in episodes])),
                  both_success_sum_learner_minus_idle_tics=sum(paired_tics))
    for arm in ARMS:
        counts = Counter(e['runs'][f'{arm}-{delay}']['delay_status'] for e in episodes)
        for status in ('goal','engine_timeout','other_terminal','live'):
            result[f'{arm}_during_delay_{status}'] = counts[status]
    return result


def status(ep):
    if ep['fixture']['status']!='usable':
        return ep['fixture']['status']
    return 'eligible_probe' if ep['runs'] else f"learner_before_probe:{ep['visit']['status']}"


def rows_for(episodes):
    ok = [e for e in episodes if e['runs']]
    groups = [('all',ok),('gt384',[e for e in ok if e['anchor']['remaining']>384])]
    for a,b in ((1,384),(385,1050),(1051,2100)):
        for delay in (0,70):
            groups.append((f'{a}-{b}:idle{delay}',[e for e in ok if a<=e['anchor']['remaining']<=b
                                                   and e['fixture']['idle_decisions']==delay]))
    return [summarize(g,items,n,h) for g,items in groups if items for n in DELAYS for h in ('native','cap96')]


async def main(smoke, workers):
    prior = json.loads((FIRST_MOVES/'freeze.json').read_text())
    plan = pilot.plan(86200,3)
    assert not {r[0] for r in plan} & {r[0] for r in prior['schedule']}
    selected = [prior['schedule'][i] for i in (0,1)] if smoke else plan
    pins = pilot.provenance(selected)
    output = OUT.with_name(OUT.name+'-smoke') if smoke else OUT
    output.mkdir(parents=True,exist_ok=False)
    fixtures = output/'fixtures'
    fixtures.mkdir()
    write_json(output/'freeze.json', dict(schedule=selected,delays=DELAYS,arms=ARMS,
                                        origin='pickup and short cap timed from pre-intervention probe',
                                        primary='paired learner minus idle on all eligible starts, both horizons',
                                        comparison='immediate fresh teacher, or identical teacher after delay',
                                        source_sha256=hash_file(Path(__file__)),
                                        probe_source_sha256=hash_file(Path(pilot.__file__)),provenance=pins))
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn'),initializer=pilot.initialize,
                             initargs=(output,selected[0][0])) as pool:
        episodes = list(tqdm(pool.map(collect,[(fixtures,row) for row in selected]),total=len(selected),desc='Learner versus idle forks'))
    assert [e['fixture']['seed'] for e in episodes] == [r[0] for r in selected]
    states = dict(Counter(map(status, episodes)))
    rows = rows_for(episodes)
    write_json(output/'outcomes.json',dict(status=states,rows=rows,episodes=episodes))
    print(json.dumps(dict(status=states,summary=[r for r in rows if r['group']=='all']),indent=2),flush=True)
    if not smoke:
        table = qualia.table('tinydoom-learner-delay-idle-v1',title='Paired effects of learner play versus equal idle time')
        print(await table.write(rows,row_ids=[f"{r['group']}:{r['delay']}:{r['horizon']}" for r in rows]),flush=True)


def verify():
    plan = json.loads((OUT/'freeze.json').read_text())
    result = json.loads((OUT/'outcomes.json').read_text())
    episodes = result['episodes']
    assert [[e['fixture'][k] for k in ('seed','driver','planned_release_limit','idle_decisions')]+[e['age']] for e in episodes] == plan['schedule']
    assert Counter(map(status,episodes)) == result['status']
    for ep in episodes:
        for name,run in ep['runs'].items():
            ends = run['action_end_tics']
            assert len(ends)==len(run['actions']) and ends[-1]<=ep['anchor']['remaining']
            assert all(0 < b-a <= 4 for a,b in zip([0,*ends[:-1]],ends,strict=True))
            pickup = run['first_pickup_tics']
            if pickup is not None:
                assert next(i for i,t in enumerate(ends,1) if t>=pickup)==run['pickup_decision']
            else:
                assert run['pickup_decision'] is None
            if run['takeover'] is not None and name!='immediate':
                delay = int(name.split('-')[1])
                assert ends[delay-1] == run['delay_elapsed_tics'] == delay*4
    assert rows_for(episodes)==result['rows']
    original = Path.cwd()
    with tempfile.TemporaryDirectory(prefix='verify-delay-replay-') as temp:
        try:
            pilot.initialize(Path(temp),plan['schedule'][0][0])
            for idle in (0,70):
                ep = next(e for e in episodes if e['runs'] and e['fixture']['idle_decisions']==idle)
                for name,trace in ep['runs'].items():
                    arm,delay = ('immediate',0) if name=='immediate' else (name.split('-')[0],int(name.split('-')[1]))
                    assert branch(ep['fixture'],OUT/'fixtures',ep['visit'],ep['anchor'],arm,delay)==trace
                print(f"Seed {ep['fixture']['seed']}: seven complete traces reproduced.")
        finally:
            os.chdir(original)
    print('Verified frozen schedule, paired statistics and statuses:',result['status'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke',action='store_true')
    mode.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        asyncio.run(main(args.smoke,args.workers))
