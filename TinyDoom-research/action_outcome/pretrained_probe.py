"""Fit identical linear pickup readouts to frozen Doom features and two control representations."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from inputs import population, verify
from score import paired_interval
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model import ActionConditionedUNet


@torch.inference_mode()
def features(images, net):
    result = []
    projection = None
    for batch in images.split(8):
        frames = batch.reshape(-1, 3, 64, 64).float() / 255
        if net is None:
            encoded = F.avg_pool2d(frames, 8)
        else:
            e1 = net.enc1(frames)
            e2 = net.enc2(F.max_pool2d(e1, 2))
            encoded = F.adaptive_avg_pool2d(net.enc3(F.max_pool2d(e2, 2)), (2, 2))
        flat = encoded.reshape(len(batch), -1).numpy()
        if projection is None:
            projection = np.random.default_rng(417).standard_normal((flat.shape[1], 256)) / 16
        result.append(flat @ projection)
    return np.concatenate(result)


def fit_and_predict(training, validation, labels):
    avg, scale = training.mean(0), training.std(0)
    scale[scale < 1e-12] = 1
    x = (training - avg) / scale
    bias = labels.mean(0)
    weights = np.linalg.solve(x.T @ x + .1 * len(x) * np.eye(x.shape[1]), x.T @ (labels - bias))
    return ((validation - avg) / scale) @ weights + bias


def compare(a, b):
    delta = a - b
    return dict(gained=int((delta > 0).sum()), lost=int((delta < 0).sum()),
                mean_and_ci=paired_interval(delta))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'checkpoint', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    verify(args.inputs)
    with args.checkpoint.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != 'a96175ac59240792d9bd5e2e1769c486fca4cdc185d433fd5a3ceb75de0fcd22':
        raise ValueError('Unexpected epoch-17 checkpoint')
    torch.set_num_threads(1)
    splits = ('train', 'validation_a', 'validation_b')
    data = [population(args.inputs, s) for s in splits]
    labels = np.concatenate([p.pickup.numpy().astype(int) for p in data[1:]])
    scores = {}
    for name in ('raw', 'frozen', 'random_17', 'random_29'):
        net = None
        if name != 'raw':
            torch.manual_seed(29 if name == 'random_29' else 17)
            net = ActionConditionedUNet().eval()
            if name == 'frozen':
                net.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
        train_x, a, b = [features(p.images, net) for p in data]
        scores[name] = fit_and_predict(train_x, np.concatenate([a, b]), data[0].pickup.numpy())
        print('Completed', name, flush=True)
    scores['random_mean'] = (scores['random_17'] + scores['random_29']) / 2
    report = {}
    boundary = len(data[1].seeds)
    for split, block in [('validation_a', slice(None,boundary)), ('validation_b',slice(boundary,None)),
                         ('pooled',slice(None))]:
        goals = labels[block]
        got = {k:goals[np.arange(len(goals)), v[block].argmax(1)] for k,v in scores.items()}
        report[split] = dict(n=len(goals), pickups={k:int(v.sum()) for k,v in got.items()},
                             frozen_vs_random_mean=compare(got['frozen'],got['random_mean']),
                             frozen_vs_raw=compare(got['frozen'],got['raw']),
                             frozen_vs_continue=compare(got['frozen'],goals[:,0]))
    report['checkpoint_sha256'] = digest
    with args.out.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
