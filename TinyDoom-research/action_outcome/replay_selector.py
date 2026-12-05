"""Run pickup-gate winners in a fresh, headless 300-start ViZDoom benchmark."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch

from inputs import SEEDS
from models import OutcomeModel
from probe_stall_recovery import CELLS, CHECKPOINT, provenance, record, replay
from pixel_policy import callback, load_cpu
from score import paired_interval

OPENINGS = {'continue': (), 'left': (1,1,0,0,0,0,0,0), 'right': (2,2,0,0,0,0,0,0)}
NETS = {}


def initialize(output, models, kinds):
    global OUT, EPOCH5
    OUT = output
    scratch = OUT/'workers'/str(os.getpid())
    scratch.mkdir(parents=True, exist_ok=True)
    os.chdir(scratch)
    torch.set_num_threads(1)
    EPOCH5 = callback(load_cpu(CHECKPOINT))
    for kind in kinds:
        NETS[kind] = []
        for seed in SEEDS:
            net = OutcomeModel().eval()
            net.load_state_dict(torch.load(models/f'{kind}-{seed}.pt', map_location='cpu', weights_only=True))
            NETS[kind].append(net)


@torch.inference_mode()
def collect(seed):
    fixtures = OUT/'fixtures'
    row = record(fixtures,seed,*CELLS[(seed-410000)%len(CELLS)])
    result = dict(seed=seed, status=row['status'])
    if row['status'] == 'replay_mismatch':
        raise RuntimeError(f'Replay mismatch at {seed}')
    if row['status'] != 'usable':
        return result
    # Commit to an action before seeing any future images or outcomes.
    with replay(row,fixtures) as game:
        start = torch.from_numpy(game.history().transpose(0,3,1,2).reshape(1,12,64,64).copy())
        choices = {kind:tuple(OPENINGS)[int(torch.stack([net(start)[1].sigmoid() for net in models]).mean(0).argmax())]
                   for kind,models in NETS.items()}
    result['choices'] = choices
    arms = {}
    for name,opening in OPENINGS.items():
        with replay(row,fixtures) as game:
            for step in range(96):
                if game.end or game.goal_tic is not None:
                    break
                game.step(opening[step] if step < len(opening) else EPOCH5(game.history()))
            arms[name] = int(game.goal_tic is not None)
    result['outcomes'] = arms
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('models','metrics','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    gates=json.loads(args.metrics.read_text())['decision']
    winners=[k for k in ('direct','auxiliary') if gates[k]['offline_pickup_gate']]
    if not winners:
        raise ValueError('No model cleared the prespecified gate for fresh pickup evaluation')
    output=args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output/'fixtures').mkdir()
    seeds=list(range(410000,410300))
    (output/'freeze.json').write_text(json.dumps(dict(winners=winners,engine=provenance(seeds)),indent=2))
    rows=[]
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn'),initializer=initialize,
                             initargs=(output,args.models.resolve(),winners)) as pool:
        with (output/'rows.jsonl').open('x') as stream:
            for value in pool.map(collect,seeds):
                rows.append(value)
                stream.write(json.dumps(value)+'\n')
                stream.flush()
    live=[r for r in rows if r['status']=='usable']
    ref=np.array([r['outcomes']['continue'] for r in live])
    coin=np.array([(r['outcomes']['left']+r['outcomes']['right'])/2 for r in live])
    summary=dict(scheduled=len(seeds),usable=len(live),epoch5=int(ref.sum()),random_turn_expected=float(coin.sum()),models={})
    for k in winners:
        score=np.array([r['outcomes'][r['choices'][k]] for r in live])
        delta=score-ref
        summary['models'][k]=dict(pickups=int(score.sum()), gained=int((delta>0).sum()), lost=int((delta<0).sum()),
                vs_epoch5=paired_interval(delta),vs_random_turn=paired_interval(score-coin))
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    main()
