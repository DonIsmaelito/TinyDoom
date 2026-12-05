"""Paired CPU benchmark for the archived playing policies. See CPU_BENCHMARK.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch

# These imports come from the pinned research snapshot's branch_policy directory.
from probe_stall_recovery import (CELLS, CHECKPOINT, ROOT, Maze, Navigator, hash_file,
                                  privileged_game, provenance, read_pose, record, replay)
from environment import MixedPolicy
from memory_policy import MemoryPolicy, RGBStream
from pixel_policy import callback, load_cpu
from score_memory_pair import prefix_rgb

MODELS = {}


def initialize(output):
    global PANEL, EPOCH5, MAZE
    PANEL = output
    scratch = PANEL/'workers'/str(os.getpid())
    scratch.mkdir(parents=True, exist_ok=True)
    os.chdir(scratch)
    torch.set_num_threads(1)
    EPOCH5 = callback(load_cpu(CHECKPOINT))
    scout = privileged_game(411999)
    try:
        MAZE = Maze(scout.get_state())
    finally:
        scout.close()
    for collection in ('memory', 'supervision'):
        base = ROOT/f'TinyDoom-research/results/live-policy-{collection}-paired-v1'
        for spec in json.loads((base/'final-checkpoints.json').read_text())['checkpoints']:
            path = base/spec['path']
            if hash_file(path) != spec['sha256']:
                raise ValueError(f'Unexpected checkpoint {path}')
            net = MemoryPolicy().eval()
            net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
            MODELS[f"{spec['arm']}-{spec['seed']}"] = net


@torch.inference_mode()
def run_one(seed):
    fixture = PANEL/'fixtures'
    row = record(fixture, seed, *CELLS[(seed-412000) % len(CELLS)])
    result = dict(seed=seed,status=row['status'],driver=row['driver'])
    if row['status'] == 'replay_mismatch':
        raise ValueError(f'Replay mismatch at {seed}')
    if row['status'] != 'usable':
        return result
    prefix = prefix_rgb(row, fixture)
    result.update(anchor=row['observation_sha256'], remaining=row['anchor']['remaining_tics'], runs={})
    for name in ('script','teacher','epoch5',*MODELS):
        with replay(row, fixture) as game:
            if name == 'script':
                script = MixedPolicy(np.random.default_rng(seed+100000))
            elif name == 'teacher':
                navigator = Navigator(MAZE)
            elif name in MODELS:
                continuous = name.startswith('continuous-')
                stream = RGBStream(MODELS[name], 'continuous' if continuous else 'four')
                if continuous:
                    _, stream.hidden = stream.model(prefix[:-1].unsqueeze(0))
                else:
                    for frame in prefix[-4:-1]:
                        stream.observe(frame)
            actions = []
            pickup = None
            while not game.end:
                if name == 'script':
                    action = script.next_action()
                elif name == 'teacher':
                    action = navigator.choose(read_pose(game.game))
                elif name == 'epoch5':
                    action = EPOCH5(game.history())
                else:
                    action = int(stream.observe(torch.from_numpy(game.frames[-1].copy())).argmax())
                game.step(action)
                actions.append(action)
                if name == 'script' and not game.end and game.motion == 'wall_blocked':
                    script.blocked()
                if game.goal_tic is not None and pickup is None:
                    pickup = len(actions)
                if len(actions) > 525:
                    raise RuntimeError('Native decision budget exceeded')
            result['runs'][name] = dict(pickup=pickup,stop=game.end,decisions=len(actions),
                                         trace_sha256=hashlib.sha256(bytes(actions)).hexdigest())
    return result


def summarize(rows):
    live=[r for r in rows if r['status']=='usable']
    report=dict(scheduled=len(rows),usable=len(live),methods={},paired={})
    for cap in (96,525):
        scores={k:np.array([int((r['runs'][k]['pickup'] or 526)<=cap) for r in live]) for k in live[0]['runs']}
        report['methods'][cap]={k:int(v.sum()) for k,v in scores.items()}
        contrasts=[(k,'epoch5') for k in scores if k!='epoch5']
        contrasts.extend((f'{a}-{seed}',f'{b}-{seed}') for seed in (0,1)
                         for a,b in [('continuous','four'),('learner','route')])
        for a,b in contrasts:
            delta=scores[a]-scores[b]
            rng=np.random.default_rng(412)
            totals=np.zeros(10000)
            for driver in ('scripted','uniform'):
                values=delta[[r['driver']==driver for r in live]]
                if len(values):
                    totals+=rng.choice(values,(10000,len(values))).sum(axis=1)
            report['paired'][f'{cap}/{a}-{b}']=dict(gained=int((delta>0).sum()),lost=int((delta<0).sum()),
                difference=float(delta.mean()),ci95=np.quantile(totals/len(live),[.025,.975]).tolist())
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    output=args.out.resolve()
    output.mkdir(parents=True,exist_ok=False)
    (output/'fixtures').mkdir()
    seeds=list(range(412000,412100))
    (output/'freeze.json').write_text(json.dumps(provenance(seeds),indent=2))
    rows=[]
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(output,)) as pool:
        with (output/'rows.jsonl').open('x') as stream:
            for row in pool.map(run_one,seeds):
                rows.append(row)
                stream.write(json.dumps(row)+'\n')
                stream.flush()
                if len(rows)%10==0:
                    print(f'{len(rows)}/{len(seeds)} complete',flush=True)
    (output/'summary.json').write_text(json.dumps(summarize(rows),indent=2)+'\n')


if __name__=='__main__':
    main()
