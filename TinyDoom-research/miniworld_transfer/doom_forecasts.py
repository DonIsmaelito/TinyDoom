"""Replay matched action forks in My Way Home for the original CNN, GRU and epoch 17."""
import argparse
from collections import deque
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from collect import make_game, read_frame, read_pose
from model import ActionConditionedUNet, rollout
from history_benchmark import load_model, measure, predict

BUTTONS = np.eye(3,dtype=int).tolist()
FUTURES = np.array([[0]*10,[1,1]+[0]*8,[2,2]+[0]*8])
HORIZONS = (1,5,10)
FINAL_HASH = 'a96175ac59240792d9bd5e2e1769c486fca4cdc185d433fd5a3ceb75de0fcd22'


def collect(game, seed):
    past=np.random.default_rng(seed).choice(3,size=12,p=[.6,.2,.2])
    truth=np.zeros((3,10,3,64,64),dtype=np.float32)
    valid=np.zeros((3,10),dtype=bool)
    for arm,actions in enumerate(FUTURES):
        game.set_seed(seed)
        game.new_episode()
        context=deque([read_frame(game)],maxlen=4)
        for a in past:
            game.make_action(BUTTONS[a],4)
            if game.is_episode_finished():
                if arm:
                    raise ValueError('Inconsistent prefix stop')
                return None
            context.append(read_frame(game))
        history=np.stack(context).transpose(0,3,1,2).astype(np.float32)/255
        anchor=(tuple(read_pose(game)),game.get_episode_time())
        if arm and (anchor!=original or not np.array_equal(history,first_history)):
            raise ValueError(f'Unequal forks on seed {seed}')
        first_history,original=history,anchor
        for t,a in enumerate(actions):
            game.make_action(BUTTONS[a],4)
            if game.is_episode_finished():
                break
            truth[arm,t]=read_frame(game).transpose(2,0,1)/255.
            valid[arm,t]=True
    return history,past[-3:],truth,valid


def shifted(anchor,offset):
    x=np.arange(anchor.shape[-1])
    return np.stack([anchor,np.take(anchor,(x-offset).clip(0,63),axis=2),
                     np.take(anchor,(x+offset).clip(0,63),axis=2)])


def calibrate(engine):
    errors=np.zeros((3,25))
    counts=np.zeros(3,dtype=int)
    for seed in range(408000,408064):
        data=collect(engine,seed)
        if data is None:
            continue
        history,_,truth,valid=data
        for i,h in enumerate(HORIZONS):
            if valid[:,h-1].all():
                counts[i]+=1
                for offset in range(25):
                    errors[i,offset]+=np.abs(shifted(history[-1],offset)[1:]-truth[1:,h-1]).mean()
    if not counts.all():
        raise ValueError('Insufficient calibration data')
    return errors.argmin(axis=1).tolist(),counts.tolist()


def interval(values):
    x=np.array(values)
    rng=np.random.default_rng(1705)
    draws=rng.choice(x,(10000,len(x)),replace=True).mean(axis=1)
    return [float(x.mean()),*np.quantile(draws,[.025,.975]).tolist()]


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('models','epoch17','out'):
        p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    if hashlib.sha256(args.epoch17.read_bytes()).hexdigest()!=FINAL_HASH:
        raise ValueError('Unexpected epoch-17 weights')
    sessions={k:load_model(args.models/f'{k}.onnx',k) for k in ('cnn','convgru')}
    torch.set_num_threads(1)
    net=ActionConditionedUNet().eval()
    net.load_state_dict(torch.load(args.epoch17,map_location='cpu',weights_only=True))
    game=make_game(407999)
    rows=[]
    try:
        offsets,calibration_counts=calibrate(game)
        for seed in range(408200,408328):
            data=collect(game,seed)
            if data is None:
                continue
            if seed==408200:
                second=collect(game,seed)
                assert all(np.array_equal(a,b) for a,b in zip(data,second,strict=True))
            history,past,truth,valid=data
            preds={k:predict(sessions['cnn' if k=='cnn' else 'convgru'],history,past,FUTURES,k)
                   for k in ('cnn','convgru','zero_history')}
            preds['ensemble']=(preds['cnn']+preds['convgru'])/2
            rgb=torch.from_numpy(np.repeat(history[-1:][None],3,axis=0))
            preds['epoch17']=rollout(net,rgb,torch.from_numpy(FUTURES)).clamp(0,1).numpy()
            for i,h in enumerate(HORIZONS):
                if not valid[:,h-1].all():
                    continue
                targets=truth[:,h-1]
                forecasts={k:v[:,h-1] for k,v in preds.items()}
                forecasts.update(repeat=np.broadcast_to(history[-1],targets.shape),shift=shifted(history[-1],offsets[i]))
                row=dict(seed=seed,horizon=h)
                for name,f in forecasts.items():
                    row[name+'_mae'],row[name+'_gap']=measure(f,targets)
                rows.append(row)
    finally:
        game.close()
    with (args.out/'scores.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result=dict(scheduled=128,calibration_scheduled=64,calibration_counts=calibration_counts,
                offsets=offsets,unit='start on one Doom map',horizons={})
    for h in HORIZONS:
        block=[r for r in rows if r['horizon']==h]
        metrics={k:interval([r[k] for r in block]) for k in rows[0] if k not in ('seed','horizon')}
        for a,b in [('convgru','cnn'),('convgru','zero_history'),('convgru','shift'),('epoch17','shift'),('epoch17','cnn')]:
            for metric in ('mae','gap'):
                metrics[f'{a}_minus_{b}_{metric}']=interval([r[a+'_'+metric]-r[b+'_'+metric] for r in block])
        result['horizons'][h]=dict(complete=len(block),metrics=metrics)
    (args.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
