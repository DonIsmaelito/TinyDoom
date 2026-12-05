"""Extend the matched learner/idle replay and track best-so-far routing cost."""
import argparse
import asyncio
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile

import numpy as np
import qualia
from tqdm import tqdm

import diagnose_learner_delay as short
from diagnose_teacher_action_sets import anchor, advance_visit, pilot
from smoke_memory_training import DEFAULT, hash_file, write_json
from environment import IDLE

OUT = DEFAULT.with_name('live-policy-long-learner-delay-v1')
DELAYS = (24, 48, 96, 192)
STALL_WINDOW = 24
STALL_COST = 16


def routing_cost(game):
    """Teacher weighted grid cost, plus distance to its selected grid node."""
    maze = pilot.MAZE
    xy = np.asarray(pilot.read_pose(game.game)[:2])
    d2 = np.square(maze.points-xy).sum(axis=1)
    i = int(np.argmin(d2+0.025*maze.costs))
    return float(maze.costs[i]+np.sqrt(d2[i]))


def progress(fixtures,row,visit,expected,trace):
    costs, blocked = [], []
    with pilot.replay(row,fixtures) as game:
        advance_visit(game,visit)
        assert anchor(game)==expected
        costs.append(routing_cost(game))
        for action,end in zip(trace['actions'][:DELAYS[-1]],trace['action_end_tics'][:DELAYS[-1]],strict=True):
            assert pilot.phase_end(game)=='live'
            if action == -1:
                game.advance(IDLE)
            else:
                game.step(action)
            assert game.tic-expected['tic']==end
            if pilot.phase_end(game)!='live':
                break
            costs.append(routing_cost(game))
            blocked.append(game.motion=='wall_blocked')
    return dict(cost=costs,blocked=blocked)


def collect(job):
    fixtures,(seed,driver,release,idle,age)=job
    row=pilot.record(fixtures,seed,driver,release,idle)
    assert row['status']!='replay_mismatch'
    ep=dict(fixture=row,age=age,visit=None,runs={})
    if row['status']!='usable':
        return ep
    visit=pilot.visits(row,fixtures,'learner',age)
    ep['visit']=visit
    if visit['status']!='live':
        return ep
    with pilot.replay(row,fixtures) as game:
        advance_visit(game,visit)
        expected=anchor(game)
    runs={'immediate':short.branch(row,fixtures,visit,expected,'immediate',0)}
    for n in DELAYS:
        for arm in short.ARMS:
            runs[f'{arm}-{n}']=short.branch(row,fixtures,visit,expected,arm,n)
        a,b=(runs[f'{arm}-{n}'] for arm in short.ARMS)
        if a['takeover'] is not None and b['takeover'] is not None:
            assert a['delay_elapsed_tics']==b['delay_elapsed_tics']==4*n
            assert a['takeover']['remaining']==b['takeover']['remaining']
    for arm in short.ARMS:
        longest=runs[f'{arm}-{DELAYS[-1]}']
        for n in DELAYS[:-1]:
            trace=runs[f'{arm}-{n}']
            assert trace['actions'][:n]==longest['actions'][:n]
            assert trace['action_end_tics'][:n]==longest['action_end_tics'][:n]
    ep.update(anchor=expected,runs=runs,progress={k:progress(fixtures,row,visit,expected,runs[k])
                                                 for k in ('immediate','learner-192')})
    return ep


def measure_progress(group,episodes,n):
    result=dict(group=group,delay=n,n=len(episodes))
    for arm in ('immediate','learner-192'):
        tag='teacher' if arm=='immediate' else 'learner'
        survivors=[np.asarray(e['progress'][arm]['cost']) for e in episodes if len(e['progress'][arm]['cost'])>n]
        best=[np.minimum.accumulate(values) for values in survivors]
        result[f'{tag}_live']=len(best)
        result[f'{tag}_stalled_last24']=sum(int(values[n-STALL_WINDOW]-values[n]<STALL_COST) for values in best)
        # Store sums and denominators, including strata with no remaining survivors.
        result[f'{tag}_best_improvement_total']=sum(float(values[0]-values[n]) for values in best)
    return result


def groups(episodes):
    ok=[e for e in episodes if e['runs']]
    yield 'all',ok
    yield 'gt384',[e for e in ok if e['anchor']['remaining']>384]
    for a,b in ((1,384),(385,1050),(1051,2100)):
        for idle in (0,70):
            yield f'{a}-{b}:idle{idle}',[e for e in ok if a<=e['anchor']['remaining']<=b and e['fixture']['idle_decisions']==idle]


def summarize(episodes):
    populations=list(groups(episodes))
    timing=[short.summarize(group,items,n,h) for group,items in populations if items for n in DELAYS for h in ('native','cap96')]
    stalls=[measure_progress(group,items,n) for group,items in populations if items for n in DELAYS]
    return timing,stalls


async def main(smoke,workers):
    prior=json.loads((short.OUT/'freeze.json').read_text())
    plan=pilot.plan(87200,3)
    assert not {r[0] for r in plan}&{r[0] for r in prior['schedule']}
    chosen=prior['schedule'][:2] if smoke else plan
    pins=pilot.provenance(chosen)
    output=OUT.with_name(OUT.name+'-smoke') if smoke else OUT
    output.mkdir(parents=True,exist_ok=False)
    fixtures=output/'fixtures'
    fixtures.mkdir()
    write_json(output/'freeze.json',dict(schedule=chosen,delays=DELAYS,source_sha256=hash_file(Path(__file__)),
               short_source_sha256=hash_file(Path(short.__file__)),provenance=pins,
               clock='Both horizons start at the probe, including intervention time.',
               stall_window=STALL_WINDOW,stall_cost=STALL_COST,
               stall='Among live windows, less than 16 units of new best weighted routing-cost progress in the last 24 decisions.'))
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn'),initializer=pilot.initialize,
                             initargs=(output,chosen[0][0])) as pool:
        episodes=list(tqdm(pool.map(collect,[(fixtures,r) for r in chosen]),total=len(chosen),desc='Long learner and idle forks'))
    assert [e['fixture']['seed'] for e in episodes]==[r[0] for r in chosen]
    statuses=dict(Counter(map(short.status,episodes)))
    timing,stalls=summarize(episodes)
    write_json(output/'outcomes.json',dict(status=statuses,timing=timing,stalls=stalls,episodes=episodes))
    print(json.dumps(dict(status=statuses,timing=[r for r in timing if r['group']=='all'],stalls=[r for r in stalls if r['group']=='all']),indent=2),flush=True)
    if not smoke:
        results=qualia.table('tinydoom-long-delay-timing-v1',title='Long learner delay versus equal idle: pickups and timing')
        print(await results.write(timing,row_ids=[f"{r['group']}:{r['delay']}:{r['horizon']}" for r in timing]),flush=True)
        table=qualia.table('tinydoom-long-delay-stalls-v1',title='Live windows with stalled best routing cost')
        print(await table.write(stalls,row_ids=[f"{r['group']}:{r['delay']}" for r in stalls]),flush=True)


def verify():
    freeze=json.loads((OUT/'freeze.json').read_text())
    data=json.loads((OUT/'outcomes.json').read_text())
    episodes=data['episodes']
    assert [[e['fixture'][k] for k in ('seed','driver','planned_release_limit','idle_decisions')]+[e['age']] for e in episodes] == freeze['schedule']
    assert Counter(map(short.status,episodes))==data['status']
    assert summarize(episodes)==(data['timing'],data['stalls'])
    for e in episodes:
        for r in e['runs'].values():
            ends=r['action_end_tics']
            assert len(ends)==len(r['actions']) and ends[-1]<=e['anchor']['remaining']
            t=r['first_pickup_tics']
            assert r['pickup_decision']==(None if t is None else int(np.searchsorted(ends,t))+1)
    origin=Path.cwd()
    with tempfile.TemporaryDirectory(prefix='verify-long-delay-') as temp:
        try:
            pilot.initialize(Path(temp),freeze['schedule'][0][0])
            for idle in (0,70):
                e=next(e for e in episodes if e['runs'] and e['fixture']['idle_decisions']==idle)
                for name,trace in e['runs'].items():
                    arm,n=('immediate',0) if name=='immediate' else (name.split('-')[0],int(name.split('-')[1]))
                    assert short.branch(e['fixture'],OUT/'fixtures',e['visit'],e['anchor'],arm,n)==trace
                assert all(progress(OUT/'fixtures',e['fixture'],e['visit'],e['anchor'],e['runs'][k])==values
                           for k,values in e['progress'].items())
                print(f"Seed {e['fixture']['seed']}: nine branch traces and both progress trajectories reproduced.")
        finally:
            os.chdir(origin)
    print('Reconciled frozen schedule, counts, deadlines and progress:',data['status'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    action=parser.add_mutually_exclusive_group()
    action.add_argument('--smoke',action='store_true')
    action.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    if args.verify:
        verify()
    else:
        asyncio.run(main(args.smoke,args.workers))
