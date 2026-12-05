"""Prospective matched simulator test of four frozen players voting on the next button."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

import controller_panel as panel
from memory_policy import RGBStream
from probe_stall_recovery import CELLS, provenance, record, replay

PARTS = ('route-0','route-1','learner-0','learner-1')
FIRST = 413000


@torch.inference_mode()
def run_one(seed):
    fixtures = panel.PANEL / 'fixtures'
    row = record(fixtures, seed, *CELLS[(seed - FIRST) % len(CELLS)])
    out = dict(seed=seed, driver=row['driver'], status=row['status'])
    if row['status'] == 'replay_mismatch':
        raise ValueError(f"Prefix replay failed: {seed}, {row.get('error')}")
    if row['status'] != 'usable':
        return out
    out['pickups'] = {}
    for name in ('epoch5',*PARTS,'vote'):
        with replay(row, fixtures) as game:
            keys = PARTS if name == 'vote' else () if name == 'epoch5' else (name,)
            streams = [RGBStream(panel.MODELS[k],'four') for k in keys]
            for rgb in game.history()[:-1]:
                for stream in streams:
                    stream.observe(torch.from_numpy(rgb.copy()))
            steps = 0
            while not game.end and game.goal_tic is None:
                if streams:
                    rgb = torch.from_numpy(game.frames[-1].copy())
                    logits = [stream.observe(rgb) for stream in streams]
                    probabilities = torch.stack(logits).softmax(dim=1).mean(0)
                    action = int(probabilities.argmax()) if name=='vote' else int(logits[0].argmax())
                else:
                    action = panel.EPOCH5(game.history())
                game.step(action)
                steps += 1
                if steps > 525:
                    raise ValueError('Exceeded the native round budget')
            out['pickups'][name] = steps if game.goal_tic is not None else None
    return out


def difference(vote, other, drivers):
    delta = vote - other
    rng = np.random.default_rng(413)
    boot = np.zeros(10000)
    for driver in np.unique(drivers):
        group = delta[drivers==driver]
        boot += rng.choice(group,(10000,len(group)),replace=True).sum(1)
    return dict(mean=float(delta.mean()),ci95=np.quantile(boot/len(delta),[.025,.975]).tolist(),
                gained_equivalent=float(delta.clip(min=0).sum()),lost_equivalent=float((-delta).clip(min=0).sum()))


def summarize(rows):
    live = [r for r in rows if r['status']=='usable']
    drivers = np.array([r['driver'] for r in live])
    report = dict(scheduled=len(rows),usable=len(live),methods={},paired={})
    for cap in (96,525):
        outcomes={k:np.array([int((r['pickups'][k] or 526)<=cap) for r in live]) for k in live[0]['pickups']}
        outcomes['uniform_single'] = np.mean([outcomes[k] for k in PARTS],axis=0)
        report['methods'][str(cap)] = {k:float(v.sum()) for k,v in outcomes.items()}
        report['paired'][str(cap)] = {k:difference(outcomes['vote'],v,drivers) for k,v in outcomes.items() if k!='vote'}
    native=report['paired']['525']['route-1']
    short=report['paired']['96']['route-1']
    report['provisional_native_win']=native['mean']>=.05 and native['ci95'][0]>0 and short['mean']>=-.02
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    args=p.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/'fixtures').mkdir()
    seeds=list(range(FIRST,FIRST+100))
    (out/'freeze.json').write_text(json.dumps(provenance(seeds),indent=2))
    rows=[]
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn'),initializer=panel.initialize,initargs=(out,)) as pool:
        with (out/'rows.jsonl').open('x') as stream:
            for row in pool.map(run_one,seeds):
                rows.append(row)
                stream.write(json.dumps(row)+'\n')
                stream.flush()
                if len(rows)%20==0:
                    print(f'{len(rows)}/{len(seeds)} complete',flush=True)
    (out/'summary.json').write_text(json.dumps(summarize(rows),indent=2)+'\n')


if __name__=='__main__':
    main()
