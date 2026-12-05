"""Score fixed-budget supervision continuations on untouched development starts."""
import argparse
import asyncio
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import qualia
import torch
from tqdm import tqdm

from pilot_matched_supervision import CHECKPOINT, provenance, record, replay
from score_memory_pair import paired_interval, success
from verify_memory_pair import outcome
from memory_policy import RGBStream
from pixel_policy import callback, load_cpu
from train_matched_supervision import OUT, PILOT, MEMORY, SEEDS, MemoryPolicy, hash_file, write_json

MODELS = {}
BASELINE = None


def initialize(directory, checkpoints, starting):
    global BASELINE
    torch.set_num_threads(1)
    scratch = directory/'workers'/str(os.getpid())
    scratch.mkdir(parents=True)
    os.chdir(scratch)
    for item, root, name in [(r, OUT, f"{r['arm']}-{r['seed']}") for r in checkpoints] + [
            (r, MEMORY, f'initial-{k}') for k,r in starting.items()]:
        path = root/item['path']
        assert hash_file(path) == item['sha256']
        model = MemoryPolicy().train(False)
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        MODELS[name] = model
    BASELINE = callback(load_cpu(CHECKPOINT))


def drive(row, fixtures, name):
    with replay(row, fixtures) as game:
        stream = None if name == 'epoch5' else RGBStream(MODELS[name], 'four')
        if stream is not None:
            for rgb in game.history()[:-1]:
                stream.observe(torch.from_numpy(rgb.copy()))
        start = game.tic
        pick = None
        actions, ticks, times = [], [], []
        while not game.end:
            before = perf_counter()
            action = (BASELINE(game.history()) if stream is None else
                      int(stream.observe(torch.from_numpy(game.frames[-1].copy())).argmax()))
            times.append(perf_counter()-before)
            game.step(action)
            actions.append(action)
            ticks.append(game.tic-start)
            if game.goal_tic is not None and pick is None:
                pick = len(actions)
            assert len(actions) <= 525
        return dict(pickup_decision=pick, first_pickup_tic=game.goal_tic, outcome=game.end,
                    actions=actions, action_end_tics=ticks, elapsed_tics=ticks[-1], latency_seconds=times)


def score_one(job):
    fixtures, spec = job
    row = record(fixtures,*spec)
    if row['status']=='replay_mismatch':
        raise ValueError(f"Replay mismatch for {row['seed']}")
    runs = {name:drive(row,fixtures,name) for name in ['epoch5', *MODELS]} if row['status']=='usable' else {}
    return dict(fixture=row,runs=runs)


def summarize(group, episodes, seed, horizon):
    keys = [f'route-{seed}',f'learner-{seed}',f'initial-{seed}','epoch5']
    route, learner, initial, old = (np.array([success(e['runs'][key],horizon) for e in episodes], dtype=bool) for key in keys)
    delta = learner.astype(int) - route
    lo,hi = paired_interval(episodes,delta)
    assert all(outcome(e['runs'][k],e['fixture']['anchor'],horizon) == bool(values[i])
               for k,values in zip(keys,(route,learner,initial,old),strict=True) for i,e in enumerate(episodes))
    return dict(group=group,seed=seed,horizon=horizon,usable=len(episodes),route=int(route.sum()),
                learner=int(learner.sum()),initial=int(initial.sum()),epoch5=int(old.sum()),
                route_only=int((route & ~learner).sum()),learner_only=int((learner & ~route).sum()),
                both=int((route & learner).sum()),neither=int((~route & ~learner).sum()),gain=float(delta.mean()),
                paired_ci_low=lo,paired_ci_high=hi,learner_only_vs_initial=int((learner & ~initial).sum()),
                initial_only_vs_learner=int((initial & ~learner).sum()))


async def main(workers, smoke):
    source_file = PILOT/'freeze.json'
    source = json.loads(source_file.read_text())
    plan_file = OUT/'training-freeze.json'
    training = json.loads(plan_file.read_text())
    initial = training['initial_checkpoints']
    assert training['pilot_freeze_sha256'] == hash_file(source_file)
    if smoke:
        plan = [row[:4] for row in source['training_schedule'][:2]]
        final = dict(checkpoints=[])
        directory = OUT/'score-smoke'
        seeds = ()
    else:
        seal = OUT/'final-checkpoints.json'
        final = json.loads(seal.read_text())
        assert final['training_plan_sha256'] == hash_file(plan_file)
        assert len(final['checkpoints']) == 4 and {r['updates'] for r in final['checkpoints']} == {training['updates']}
        plan = source['reserved_development_schedule']
        directory = OUT/'development'
        seeds = SEEDS
    pins = provenance(plan)['sha256']
    assert all(source['provenance']['sha256'][k] == v for k,v in pins.items())
    directory.mkdir(exist_ok=False)
    fixtures = directory/'fixtures'
    fixtures.mkdir()
    write_json(directory/'evaluation-freeze.json', dict(schedule=plan, scoring_file_sha256=hash_file(Path(__file__)),
                 training_plan_sha256=hash_file(plan_file), checkpoints=final['checkpoints'], starting_checkpoints=initial,
                 primary='native pickups, remaining tics >384', frozen_epoch5_sha256=hash_file(CHECKPOINT)))
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn'),initializer=initialize,
                             initargs=(directory,final['checkpoints'],initial)) as pool:
        episodes = list(tqdm(pool.map(score_one,[(fixtures,spec) for spec in plan]),total=len(plan),desc='Paired fresh replays'))
    assert [[e['fixture'][key] for key in ('seed','driver','planned_release_limit','idle_decisions')] for e in episodes] == plan
    usable = [e for e in episodes if e['runs']]
    groups = [('all',usable),('gt384',[e for e in usable if e['fixture']['anchor']['remaining_tics']>384])]
    for a,b in ((1,384),(385,1050),(1051,2100)):
        for idle in (0,70):
            groups.append((f'{a}-{b}:idle{idle}', [e for e in usable if a<=e['fixture']['anchor']['remaining_tics']<=b
                                                   and e['fixture']['idle_decisions']==idle]))
    rows = [summarize(group,entries,seed,horizon) for group,entries in groups if entries
            for seed in seeds for horizon in ('native','cap96')]
    status = dict(Counter(e['fixture']['status'] for e in episodes))
    payload = dict(status=status,rows=rows,episodes=episodes)
    write_json(directory/'outcomes.json',payload)
    assert json.loads((directory/'outcomes.json').read_text()) == json.loads(json.dumps(payload))
    print(json.dumps(dict(status=status,main=[r for r in rows if r['group'] in ('all','gt384')]),indent=2),flush=True)
    if not smoke:
        table = qualia.table('tinydoom-matched-supervision-development-v1',title='Paired route and learner supervision pickups')
        print(await table.write(rows,row_ids=[f"{r['group']}:{r['seed']}:{r['horizon']}" for r in rows]),flush=True)


def verify():
    dev = OUT/'development'
    saved = json.loads((dev/'outcomes.json').read_text())
    freeze = json.loads((dev/'evaluation-freeze.json').read_text())
    origin = Path.cwd()
    with tempfile.TemporaryDirectory(prefix='supervision-verification-') as scratch:
        try:
            initialize(Path(scratch),freeze['checkpoints'],freeze['starting_checkpoints'])
            for idle in (0,70):
                ep = next(e for e in saved['episodes'] if e['runs'] and e['fixture']['idle_decisions']==idle)
                for name,trace in ep['runs'].items():
                    rerun = drive(ep['fixture'],dev/'fixtures',name)
                    assert {k:v for k,v in rerun.items() if k!='latency_seconds'} == {k:v for k,v in trace.items() if k!='latency_seconds'}
                print(f"Seed {ep['fixture']['seed']}: native decisions and pickup tics reproduced across the pair and baselines.")
        finally:
            os.chdir(origin)
    print('Verified recorded development statuses:', saved['status'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify',action='store_true')
    mode.add_argument('--smoke',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        asyncio.run(main(args.workers,args.smoke))
