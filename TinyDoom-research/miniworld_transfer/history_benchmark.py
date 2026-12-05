"""Compare frozen demo exports on the same action forks with aligned real history."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

HASHES = dict(cnn='4614f4b14c649c81d8348b6c6fd748d7808256ee4f0988970b6d583954d0e87a',
              convgru='2431c779560bf2c3038e484b033e2ebaabbc913cc70c9f80d7c7e2c318725b89')


def load_model(path, name):
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(f'Unexpected export {name}')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def advance(session, frame, action, hidden):
    feed = {'frame': frame[None], 'action': np.array([action], dtype=np.int64)}
    if hidden is not None:
        feed['hidden'] = hidden
    result = session.run(None, feed)
    return result[0][0].clip(0, 1), result[1] if len(result) == 2 else None


def predict(session, history, past_actions, futures, kind):
    init = None
    if kind != 'cnn':
        init = np.zeros((1, 96, 16, 16), np.float32)
        if kind == 'convgru':
            for frame, action in zip(history[:-1], past_actions, strict=True):
                _, init = advance(session, frame, action, init)
    arms = []
    for actions in futures:
        frame, hidden = history[-1], init
        frames = []
        for action in actions:
            frame, hidden = advance(session, frame, action, hidden)
            frames.append(frame)
        arms.append(frames)
    return np.array(arms)


def measure(pred, truth):
    matrix = np.abs(pred[:, None] - truth[None, :]).mean(axis=(2, 3, 4))
    gap = (matrix[1, 2]+matrix[2, 1]-matrix[1, 1]-matrix[2, 2])/2
    return float(np.diag(matrix).mean()), float(gap)


def layout_interval(rows, function):
    groups = {}
    for row in rows:
        groups.setdefault(row['layout'], []).append(function(row))
    x = np.array([np.mean(values) for values in groups.values()])
    rng = np.random.default_rng(1705)
    means = rng.choice(x, (10000, len(x)), replace=True).mean(axis=1)
    return [float(x.mean()), *np.quantile(means, [.025, .975]).tolist()]


def evaluate(args):
    manifest = json.loads((args.forks/'manifest.json').read_text())
    sessions = {k: load_model(args.models/f'{k}.onnx', k) for k in HASHES}
    rows = []
    methods = ('repeat','shift','cnn','convgru','zero_history','ensemble')
    for item in manifest['rows']:
        if item['status'] != 'saved':
            continue
        path = args.forks/f'{item["seed"]}.npz'
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Wrong fork hash')
        with np.load(path, allow_pickle=False) as data:
            assert np.all(data['history'][-1] == data['frames'][:, 0])
            history = data['history'].transpose(0, 3, 1, 2).astype(np.float32) / 255
            predictions = {mode:predict(sessions['cnn' if mode=='cnn' else 'convgru'], history,
                                        data['history_actions'], data['actions'], mode)
                           for mode in ('cnn','convgru','zero_history')}
            predictions['ensemble'] = (predictions['cnn']+predictions['convgru'])/2
            for h, offset in ((1,11), (5,24), (10,24)):
                if not data['valid'][:, h].all():
                    continue
                truth = data['frames'][:, h].transpose(0, 3, 1, 2).astype(np.float32)/255
                anchor = history[-1]
                x = np.arange(anchor.shape[-1])
                shift = np.stack([anchor, np.take(anchor, (x-offset).clip(0,63), axis=2),
                                  np.take(anchor, (x+offset).clip(0,63), axis=2)])
                forecasts = {k:v[:,h-1] for k,v in predictions.items()}
                forecasts.update(repeat=np.broadcast_to(anchor, truth.shape), shift=shift)
                row = dict(seed=item['seed'],layout=item['layout'],horizon=h)
                for mode in methods:
                    row[mode+'_mae'],row[mode+'_gap']=measure(forecasts[mode],truth)
                rows.append(row)
    args.out.mkdir(exist_ok=False, parents=True)
    with (args.out/'scores.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result=dict(scheduled=len(manifest['rows']), prefix_terminal=sum(i['status']!='saved' for i in manifest['rows']),
                hashes=HASHES, ort=ort.__version__, horizons={})
    for h in (1,5,10):
        block=[r for r in rows if r['horizon']==h]
        metrics={key:layout_interval(block, lambda r:r[key]) for key in rows[0] if key.endswith(('_mae','_gap'))}
        for control in ('cnn','zero_history','shift'):
            for metric in ('gap','mae'):
                key=f'convgru_minus_{control}_{metric}'
                metrics[key]=layout_interval(block,lambda r:r['convgru_'+metric]-r[control+'_'+metric])
        result['horizons'][h]=dict(complete=len(block),layouts=len({r['layout'] for r in block}),metrics=metrics)
    (args.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('models','forks','out'):
        parser.add_argument('--'+key,required=True,type=Path)
    evaluate(parser.parse_args())
