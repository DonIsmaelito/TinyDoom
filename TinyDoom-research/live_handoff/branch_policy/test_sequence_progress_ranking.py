"""Check whether true route progress ranks pickups after equal-length decisions."""
import argparse
import asyncio
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile

import numpy as np
import qualia
from tqdm import tqdm

from diagnose_long_learner_delay import OUT as PRIOR, routing_cost
from diagnose_teacher_action_sets import anchor, advance_visit, pilot
from smoke_memory_training import DEFAULT, hash_file, write_json
from environment import IDLE, MixedPolicy

OUT = DEFAULT.with_name('live-policy-sequence-ranking-v1')
STEPS, CUT = 24, 96
ARMS = ('learner','idle','script','uniform')
GATE = dict(min_discordant_probes=20,min_non_idle_discordant_probes=10,min_accuracy=.60,
            require_ci_lower_above=.50,require_positive_top_pickup_gain=True)


def branch(row, fixtures, visit, expected, arm):
    rng=np.random.default_rng(row['seed']+200000)
    script=MixedPolicy(rng)
    with pilot.replay(row,fixtures) as game:
        advance_visit(game,visit)
        assert anchor(game)==expected
        start=game.tic
        start_cost=routing_cost(game)
        actions,ends=[],[]
        for _ in range(STEPS):
            if pilot.phase_end(game)!='live':
                break
            if arm=='idle':
                action=-1
                game.advance(IDLE)
            else:
                if arm=='learner':
                    action=pilot.POLICY(game.history())
                elif arm=='script':
                    action=script.next_action()
                else:
                    action=rng.integers(3)
                game.step(int(action))
                if arm=='script' and not game.end and game.motion=='wall_blocked':
                    script.blocked()
            actions.append(int(action))
            ends.append(game.tic-start)
        prefix_status=pilot.phase_end(game)
        continuation_state=anchor(game) if prefix_status=='live' else None
        change=start_cost-routing_cost(game) if continuation_state else None
        if continuation_state:
            assert len(actions)==STEPS and ends[-1]==4*STEPS
        teacher=pilot.Navigator(pilot.MAZE)
        while not game.end:
            action=int(teacher.choose(pilot.read_pose(game.game)))
            game.step(action)
            actions.append(action)
            ends.append(game.tic-start)
            assert len(actions)<=525
        pickup=None if game.goal_tic is None else game.goal_tic-start
        return dict(prefix_status=prefix_status,progress=change,start_cost=start_cost,
                    continuation_state=continuation_state,pickup_tics=pickup,
                    pickup_decision=None if pickup is None else int(np.searchsorted(ends,pickup))+1,
                    actions=actions,action_end_tics=ends,outcome=game.end)


def collect(job):
    fixtures,(seed,driver,release,idle,age)=job
    row=pilot.record(fixtures,seed,driver,release,idle)
    assert row['status']!='replay_mismatch'
    ep=dict(fixture=row,age=age,visit=None,runs={})
    if row['status']!='usable':
        return ep
    ep['visit']=visit=pilot.visits(row,fixtures,'learner',age)
    if visit['status']!='live':
        return ep
    with pilot.replay(row,fixtures) as game:
        advance_visit(game,visit)
        common=anchor(game)
    ep.update(anchor=common,runs={arm:branch(row,fixtures,visit,common,arm) for arm in ARMS})
    assert len({v['start_cost'] for v in ep['runs'].values()})==1
    return ep


def success(r):
    return r['pickup_decision'] is not None and r['pickup_decision']<=CUT


def select(runs,arms):
    def priority(name):
        r=runs[name]
        if r['prefix_status']=='goal':
            return 2,-r['pickup_tics']
        if r['prefix_status']=='live':
            return 1,r['progress']
        return 0,0
    return max(arms,key=priority)  # Frozen order makes the learner the tie-break.


def paired_accuracy(runs,arms):
    wins, losses, ties=0,0,0
    for a,b in combinations((runs[name] for name in arms),2):
        if a['prefix_status']!='live' or b['prefix_status']!='live' or success(a)==success(b):
            continue
        winner,loser=(a,b) if success(a) else (b,a)
        diff=winner['progress']-loser['progress']
        wins+=diff>1e-9
        losses+=diff< -1e-9
        ties+=abs(diff)<=1e-9
    return wins,losses,ties


def interval(samples):
    if not len(samples):
        return None,None
    rng=np.random.default_rng(2027)
    values=rng.choice(samples,size=(10000,len(samples))).mean(axis=1)
    return tuple(map(float,np.quantile(values,[.025,.975])))


def summarize(group,episodes,arms):
    n=len(episodes)
    triples=[paired_accuracy(e['runs'],arms) for e in episodes]
    usable=[(w,l,t) for w,l,t in triples if w+l+t]
    scores=[(w+.5*t)/(w+l+t) for w,l,t in usable]
    wins,losses,ties=(map(int,np.asarray(usable).sum(axis=0)) if usable else (0,0,0))
    lo,hi=interval(scores)
    top=[select(e['runs'],arms) for e in episodes]
    picked=np.array([success(e['runs'][k]) for e,k in zip(episodes,top,strict=True)],dtype=bool)
    learner=np.array([success(e['runs']['learner']) for e in episodes],dtype=bool)
    menu_ceiling=sum(any(success(e['runs'][k]) for k in arms) for e in episodes)
    return dict(group=group,n=n,discordant_probes=len(scores),paired_wins=wins,paired_losses=losses,paired_ties=ties,
                mean_probe_accuracy=float(np.mean(scores)) if scores else None,accuracy_ci_low=lo,accuracy_ci_high=hi,
                geometry_pickups=int(picked.sum()),learner_pickups=int(learner.sum()),menu_ceiling=menu_ceiling,
                geometry_only=int((picked&~learner).sum()),learner_only=int((learner&~picked).sum()),
                **{f'{a}_pickups':sum(success(e['runs'][a]) for e in episodes) for a in ARMS if a!='learner'},
                **{f'{a}_chosen':top.count(a) for a in ARMS})


def summaries(episodes):
    retained=[e for e in episodes if e['runs']]
    return [summarize(label,group,arms) for label,group,arms in (
        ('all',retained,ARMS),('nonidle',retained,tuple(k for k in ARMS if k!='idle')),
        ('gt384',[e for e in retained if e['anchor']['remaining']>384],ARMS)) if group]


def status(e):
    r=e['fixture']['status']
    return r if r!='usable' else ('eligible_probe' if e['runs'] else f"learner_before_probe:{e['visit']['status']}")


def passed(rows):
    a,b=rows[:2]
    return (a['discordant_probes']>=GATE['min_discordant_probes']
            and b['discordant_probes']>=GATE['min_non_idle_discordant_probes']
            and a['mean_probe_accuracy']>=GATE['min_accuracy']
            and a['accuracy_ci_low']>GATE['require_ci_lower_above']
            and b['mean_probe_accuracy']>.5
            and a['geometry_only']>a['learner_only'])


async def main(smoke,workers):
    prior=json.loads((PRIOR/'freeze.json').read_text())
    plan=pilot.plan(88200,3)
    assert not {r[0] for r in plan}&{r[0] for r in prior['schedule']}
    chosen=prior['schedule'][:2] if smoke else plan
    pins=pilot.provenance(chosen)
    out=OUT.with_name(OUT.name+'-smoke') if smoke else OUT
    out.mkdir(parents=True,exist_ok=False)
    fixtures=out/'fixtures'
    fixtures.mkdir()
    write_json(out/'freeze.json',dict(schedule=chosen,actors=ARMS,decisions=STEPS,cut=CUT,gate=GATE,
              target='Change in weighted routing cost, at equal elapsed time; primary rank uses only live outcome-discordant pairs.',
              source_hash=hash_file(Path(__file__)),routing_source_hash=hash_file(Path(__file__).with_name('diagnose_long_learner_delay.py')),
              provenance=pins))
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn'),initializer=pilot.initialize,initargs=(out,chosen[0][0])) as pool:
        episodes=list(tqdm(pool.map(collect,[(fixtures,r) for r in chosen]),total=len(chosen),desc='Progress-ranking replays'))
    rows=summaries(episodes)
    payload=dict(status=dict(Counter(map(status,episodes))),rows=rows,gate_passed=passed(rows),episodes=episodes)
    write_json(out/'outcomes.json',payload)
    print(json.dumps({k:payload[k] for k in ('status','rows','gate_passed')},indent=2),flush=True)
    if not smoke:
        table=qualia.table('tinydoom-sequence-progress-ranking-v1',title='True route progress versus short-deadline pickup ranking')
        print(await table.write(rows,row_ids=[r['group'] for r in rows]),flush=True)


def verify():
    freeze=json.loads((OUT/'freeze.json').read_text())
    data=json.loads((OUT/'outcomes.json').read_text())
    assert [[e['fixture'][k] for k in ('seed','driver','planned_release_limit','idle_decisions')]+[e['age']] for e in data['episodes']]==freeze['schedule']
    assert Counter(map(status,data['episodes']))==data['status']
    assert summaries(data['episodes'])==data['rows'] and passed(data['rows'])==data['gate_passed']
    origin=Path.cwd()
    with tempfile.TemporaryDirectory(prefix='verify-progress-ranking-') as temp:
        try:
            pilot.initialize(Path(temp),freeze['schedule'][0][0])
            for idle in (0,70):
                e=next(e for e in data['episodes'] if e['runs'] and e['fixture']['idle_decisions']==idle)
                assert all(branch(e['fixture'],OUT/'fixtures',e['visit'],e['anchor'],arm)==r for arm,r in e['runs'].items())
                print(f"Seed {e['fixture']['seed']}: all four candidate traces and progress scores reproduced.")
        finally:
            os.chdir(origin)
    print('Verified frozen schedule, ranking and denominators:',data['status'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke',action='store_true')
    mode.add_argument('--verify',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.verify:
        verify()
    else:
        asyncio.run(main(args.smoke,args.workers))
