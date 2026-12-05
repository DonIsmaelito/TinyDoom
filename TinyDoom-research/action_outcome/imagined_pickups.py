"""Score the pickup value of adding six simulated pictures to the observed handoff."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from inputs import population, verify
from pretrained_probe import ActionConditionedUNet, compare, features, fit_and_predict

WEIGHTS = 'a96175ac59240792d9bd5e2e1769c486fca4cdc185d433fd5a3ceb75de0fcd22'
ACTIONS = torch.tensor([[0,0,0,0,0], [1,1,0,0,0], [2,2,0,0,0]])


@torch.inference_mode()
def imagined(batch, net):
    frame = batch.repeat_interleave(3, dim=0)
    actions = ACTIONS.repeat(len(batch), 1)
    views = []
    for step in range(5):
        frame, _ = net(frame, actions[:, step], None)
        frame = frame.clamp(0, 1)
        if step in (0, 4):
            views.append(F.avg_pool2d(frame, 8).reshape(len(batch), 3, -1))
    return torch.stack(views, 1).flatten(1)


def reference(batch, offsets):
    views = []
    index = torch.arange(batch.shape[-1])
    for offset in offsets:
        for direction in (0, 1, -1):
            image = batch.index_select(-1, (index - direction * offset).clamp(0, 63))
            views.append(F.avg_pool2d(image, 8).flatten(1))
    return torch.stack(views, 1).flatten(1)


def future_features(data, net, offsets, projection):
    parts = []
    for images in data.images.split(8):
        batch = images[:, -3:].float() / 255
        flat = imagined(batch, net) if net is not None else reference(batch, offsets)
        parts.append(flat.numpy() @ projection)
    return np.concatenate(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'checkpoint', 'calibration', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    verify(args.inputs)
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError('Unexpected Doom world model')
    torch.set_num_threads(2)
    net = ActionConditionedUNet().eval()
    net.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    splits = ('train','validation_a','validation_b')
    data = [population(args.inputs, s) for s in splits]
    anchor = [features(d.images, None) for d in data]
    projection = np.random.default_rng(418).standard_normal((6 * 3 * 8 * 8, 256)) / 16
    scores = {}
    for name in ('observed','world_model','repeat','shift'):
        offsets = (0, 0)
        if name == 'shift':
            cal = json.loads(args.calibration.read_text())
            if cal['calibration_scheduled'] != 64:
                raise ValueError('Expected independent calibration')
            offsets = cal['offsets'][:2]
        matrices = []
        for i, split in enumerate(splits):
            x = anchor[i]
            if name != 'observed':
                extra = future_features(data[i], net if name == 'world_model' else None, offsets, projection)
                x = np.column_stack([x, extra])
            matrices.append(x)
            print(name, split, flush=True)
        scores[name] = fit_and_predict(matrices[0], np.concatenate(matrices[1:]), data[0].pickup.numpy())
    labels = np.concatenate([d.pickup.numpy().astype(int) for d in data[1:]])
    boundary = len(data[1].seeds)
    result = dict(checkpoint=WEIGHTS, shift_offsets=offsets, reports={})
    for name, block in [('validation_a',slice(None,boundary)),('validation_b',slice(boundary,None)),('pooled',slice(None))]:
        goals = labels[block]
        got = {k:goals[np.arange(len(goals)),v[block].argmax(1)] for k,v in scores.items()}
        result['reports'][name] = dict(n=len(goals), pickups={k:int(v.sum()) for k,v in got.items()},
            contrasts={k:compare(got['world_model'],v) for k,v in got.items() if k != 'world_model'},
            vs_continue=compare(got['world_model'],goals[:,0]))
    with args.out.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
