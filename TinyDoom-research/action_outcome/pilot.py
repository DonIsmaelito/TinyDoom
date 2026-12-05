"""Prepare on CPU, run matched training on CPU or one GPU, then score on CPU."""
import argparse
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from inputs import SEEDS, population, unpack, verify
from models import OutcomeModel, clearance_features, fit_baseline, objective

KINDS = ('direct', 'auxiliary')
BATCH = 64


def train_one(data, seed, kind, steps, device, directory, deadline=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = OutcomeModel().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001)
    started = time.monotonic()
    for step in range(steps):
        if deadline is not None and time.time() >= deadline - 60:
            raise TimeoutError('Stop training and release the GPU before the reservation expires')
        idx = rng.integers(len(data.seeds), size=BATCH)
        images, travel, pickup, rays = (t[idx].to(device) for t in
                                        (data.images, data.travel, data.pickup, data.rays))
        loss = objective(net(images), travel, pickup, rays, kind == 'auxiliary')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if device == 'cuda':
        torch.cuda.synchronize()
    seconds = time.monotonic() - started
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, directory / f'{kind}-{seed}.pt')
    return {'kind': kind, 'seed': seed, 'steps': step + 1, 'seconds': seconds, 'final_loss': float(loss.detach())}


def fit(args):
    smoke = args.command == 'smoke'
    device = 'cpu' if smoke else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the paid train command')
    if not smoke and args.deadline is not None and args.deadline <= time.time():
        raise ValueError('The experiment deadline has passed')
    if device == 'cuda' and (args.deadline is None or args.deadline > time.time() + 7200):
        raise ValueError('Use the original reservation start time plus at most 7200 seconds')
    timing = args.command == 'timing'
    steps = 2 if smoke else 25 if timing else args.steps
    if steps < 1:
        raise ValueError('Steps must be positive')
    data = population(args.inputs, 'train', 32 if smoke else None)
    args.out.mkdir(parents=True, exist_ok=False)
    log = []
    for seed in (SEEDS[:1] if timing else SEEDS):
        for kind in KINDS:
            run = train_one(data, seed, kind, steps, device, args.out, None if smoke else args.deadline)
            log.append(run)
            print(json.dumps(run), flush=True)
    manifest = dict(mode=args.command, runs=log, steps=steps, batch=BATCH, torch=str(torch.__version__),
                    python=platform.python_version(), numpy=np.__version__, device=device,
                    hardware=platform.machine() if device == 'cpu' else torch.cuda.get_device_name(),
                    completed_unix=time.time(), reservation_deadline=getattr(args, 'deadline', None))
    (args.out / 'completed.json').write_text(json.dumps(manifest, indent=2))
    if timing and args.deadline is not None:
        remaining = max(0, args.deadline - time.time() - 120)
        per_step = sum(r['seconds'] for r in log) / steps
        projected = min(1000, int(remaining / max(2 * per_step * 1.25, 1e-9)))
        print(f'Conservative maximum matched steps per fit: {projected}. Reserve time for shutdown.')
    if smoke:
        from score import evaluate
        weights = fit_baseline(clearance_features(args.inputs, data), data.travel.numpy())
        evaluate({'train_smoke': data}, args.inputs, weights, args.out, args.out / 'smoke-score')
        print('Smoke passed on training rows')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'smoke', 'timing', 'train', 'score'):
        sub = subs.add_parser(name)
        sub.add_argument('--inputs', type=Path, required=True)
        sub.add_argument('--out', type=Path, required=True)
        if name == 'prepare':
            sub.add_argument('--archive', required=True, type=Path)
        if name == 'train':
            sub.add_argument('--steps', type=int, default=1000)
        if name in ('timing', 'train'):
            sub.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
            sub.add_argument('--deadline', type=int, help='Unix UTC cutoff (required for CUDA)')
        if name == 'score':
            sub.add_argument('--models', type=Path, required=True)
            sub.add_argument('--baseline', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == 'prepare':
        unpack(args.archive, args.inputs)
        data = population(args.inputs, 'train')
        args.out.mkdir(parents=True, exist_ok=False)
        weights = fit_baseline(clearance_features(args.inputs, data), data.travel.numpy())
        np.save(args.out / 'baseline.npy', weights)
        print(f'Refitted the frozen clearance readout on {len(data.seeds)} training handoffs')
        return
    verify(args.inputs)
    if args.command == 'score':
        from score import evaluate
        manifest = json.loads((args.models / 'completed.json').read_text())
        if manifest['mode'] != 'train' or len(manifest['runs']) != 4:
            raise ValueError('Scoring requires all four completed pilot fits')
        blocks = {k: population(args.inputs, k) for k in ('validation_a', 'validation_b')}
        evaluate(blocks, args.inputs, np.load(args.baseline, allow_pickle=False), args.models, args.out)
    else:
        if args.command in ('timing', 'train'):
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
            torch.use_deterministic_algorithms(True)
        fit(args)


if __name__ == '__main__':
    main()
