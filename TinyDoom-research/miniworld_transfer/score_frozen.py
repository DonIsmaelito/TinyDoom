"""Score action identity before adaptation. Replay poses are never model inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model import ActionConditionedUNet, rollout

WEIGHTS = 'a96175ac59240792d9bd5e2e1769c486fca4cdc185d433fd5a3ceb75de0fcd22'


def contrasts(pred, target, start):
    # pred and target are [action, channel, height, width] on a common image scale.
    distances = np.abs(pred[:, None] - target[None, :]).mean(axis=(2, 3, 4))
    correct = distances.diagonal().mean()
    swap = (distances[1, 2] + distances[2, 1] - distances[1, 1] - distances[2, 2]) / 2
    persistence = np.abs(start - target).mean()
    return dict(pixel_mae=float(correct), persistence_mae=float(persistence),
                left_right_swap_gap=float(swap), persistence_advantage=float(persistence - correct))


@torch.inference_mode()
def score(net, data, seed, layout):
    start = torch.from_numpy(data['frames'][:, 0].copy()).permute(0, 3, 1, 2).float() / 255
    pred = rollout(net, start[:, None], torch.from_numpy(data['actions'])).clamp(0, 1).numpy()
    rows = []
    for h in (1, 5, 10):
        if data['valid'][:, h].all():
            truth = data['frames'][:, h].transpose(0, 3, 1, 2).astype(np.float32) / 255
            row = contrasts(pred[:, h-1], truth, start.numpy())
            row.update(seed=seed, layout=layout, horizon=h,
                       changed_fraction=float(np.any(truth != start.numpy(), axis=1).mean()))
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forks', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError('Expected the frozen epoch-17 Doom weights-only export')
    net = ActionConditionedUNet().eval()
    net.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location='cpu'))
    torch.set_num_threads(2)
    manifest = json.loads((args.forks/'manifest.json').read_text())
    rows = []
    for item in manifest['rows']:
        if item['status'] == 'saved':
            path = args.forks / f'{item["seed"]}.npz'
            if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError(f'Corrupt fork file {path}')
            with np.load(path, allow_pickle=False) as data:
                rows.extend(score(net, data, item['seed'], item['layout']))
    if not rows:
        raise ValueError('No complete action comparisons')
    with args.out.open('x', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for h in (1, 5, 10):
        values = [r['left_right_swap_gap'] for r in rows if r['horizon'] == h]
        if values:
            print(f'h={h}: {len(values)} complete; mean swap gap {np.mean(values):.6f}')


if __name__ == '__main__':
    main()
