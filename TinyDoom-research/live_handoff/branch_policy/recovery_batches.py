"""Load sealed route and recovery examples and build the matched continuation batches."""
import numpy as np
import torch
from tqdm import tqdm

from pixel_policy import PixelPolicy
from probe_stall_recovery import HERE, hash_file
from train_pixel_policy import BATCH, CORPUS_SHA, LR, MANIFEST, OPT_SEED
from verify_recovery_continuation import read_json

UPDATES = 256
RECOVERY_SLOTS = 16
SHARED = BATCH - RECOVERY_SLOTS
ROUTE_SEEDS = range(76032, 76192)


def load_route():
    assert hash_file(MANIFEST) == CORPUS_SHA
    rows = read_json(MANIFEST)['episodes']['train']
    assert [r['seed'] for r in rows] == list(ROUTE_SEEDS)
    frames, indices, targets, offset = [], [], [], 0
    for row in tqdm(rows, desc='Loading sealed route training split'):
        path = MANIFEST.parent / row['path']
        assert row['success'] and hash_file(path) == row['sha256']
        with np.load(path, allow_pickle=False) as item:
            rgb, actions, mask = (item[k] for k in ('frames', 'actions', 'expert_mask'))
            n = row['decisions']
            assert rgb.dtype == np.uint8 and rgb.shape == (n, 64, 64, 3)
            assert actions.dtype == np.uint8 and actions.shape == (n,) and np.all(actions < 3)
            assert mask.dtype == np.bool_ and mask.shape == (n,)
            assert item['seed'].item() == row['seed'] and item['success'].item()
            frames.append(rgb)
            indices.append(np.maximum(np.flatnonzero(mask)[:, None] + np.arange(-3, 1), 0) + offset)
            targets.append(actions[mask])
            offset += n
    return tuple(np.concatenate(parts) for parts in (frames, indices, targets))


def load_recovery(out):
    audit = read_json(out / 'verified-recovery.json')
    assert audit['replay_gate']
    assert audit['verifier_sha256'] == hash_file(HERE / 'verify_recovery_continuation.py')
    assert audit['protocol_sha256'] == hash_file(HERE / 'recovery-continuation-protocol.md')
    assert audit['manifest_sha256'] == hash_file(out / 'fixtures/manifest.json')
    assert audit['episodes_sha256'] == hash_file(out / 'episodes.jsonl')
    rgb, actions = [], []
    for row in audit['training']:
        path = out / 'labels' / row['file']
        assert hash_file(path) == row['sha256']
        with np.load(path, allow_pickle=False) as item:
            assert item['successful'].item()
            n = row['eligible']
            assert 0 < n <= len(item['action']) == len(item['rgb'])
            x, y = item['rgb'][:n], item['action'][:n]
            assert x.dtype == np.uint8 and x.shape == (n, 4, 64, 64, 3)
            assert y.dtype == np.uint8 and y.shape == (n,) and np.all(y < 3)
            assert np.bincount(y, minlength=3).tolist() == row['actions']
            rgb.append(x)
            actions.append(y)
    datasets = np.concatenate(rgb), np.concatenate(actions)
    assert len(datasets[-1]) == audit['eligible_labels']
    return datasets


def matched_indices(n_route, n_recovery, steps=UPDATES):
    route_rng = np.random.Generator(np.random.PCG64(OPT_SEED))
    recovery_rng = np.random.Generator(np.random.PCG64(OPT_SEED + 1))
    for _ in range(steps):
        yield (route_rng.choice(n_route, BATCH, replace=False),
               recovery_rng.choice(n_recovery, RECOVERY_SLOTS, replace=False))


def make_batch(route, recovery, route_idx, recovery_idx, *, mixed, device):
    frames, history, labels = route
    if mixed:
        common = route_idx[:SHARED]
        recovery_rgb, recovery_labels = recovery
        raw = np.concatenate((frames[history[common]], recovery_rgb[recovery_idx]))
        target = np.concatenate((labels[common], recovery_labels[recovery_idx]))
    else:
        raw, target = frames[history[route_idx]], labels[route_idx]
    return PixelPolicy.pixels(torch.from_numpy(raw).to(device)), torch.from_numpy(target).to(device, dtype=torch.long)
