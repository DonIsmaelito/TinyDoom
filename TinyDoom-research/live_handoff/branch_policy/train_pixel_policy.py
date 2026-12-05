"""Train one CUDA behavior-cloning policy, select using disjoint CPU online resets."""
import asyncio
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter, perf_counter_ns

import numpy as np
import qualia
import torch
from torch.nn.functional import cross_entropy
from tqdm import tqdm

from pixel_policy import PixelPolicy, callback, load_cpu

ROOT = Path(__file__).resolve().parents[3]
CLONE = ROOT / 'TinyDoom-live-benchmark'
BENCH = CLONE / 'TinyDoom-research/live_handoff/benchmark'
RESULTS = ROOT / 'TinyDoom-research/results'
MANIFEST = RESULTS / 'live-policy-e185e43-corpus/ready.json'
OUTPUT = RESULTS / 'live-policy-e185e43'
CORPUS_SHA = '49c46c9d82c5b4a29f7fefae2c95ffeb4f8ebfb8673632b7535d40de8b948001'
GIT_SHA = 'e185e43f3efd74424f5ba88aeb75225b09b16d67'
EPOCHS = (2, 5, 10)
ONLINE = tuple(range(77040, 77048))
OPT_SEED = 2027
BATCH = 128
LR = 0.001
CAP = 525
sys.path.insert(0, str(BENCH))
from environment import Round  # noqa: E402


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def save_json(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def load_split(rows, seeds):
    if [row['seed'] for row in rows] != list(seeds):
        raise ValueError('Corpus reset schedule mismatch')
    frames, indices, labels, offset = [], [], [], 0
    for row in tqdm(rows, desc=f'Verify corpus from seed {seeds.start}'):
        file = MANIFEST.parent / row['path']
        if digest(file) != row['sha256'] or not row['success']:
            raise ValueError(f'Invalid corpus episode: {file}')
        with np.load(file, allow_pickle=False) as episode:
            rgb, act, mask = (episode[k] for k in ('frames', 'actions', 'expert_mask'))
            n = row['decisions']
            if (rgb.shape != (n, 64, 64, 3) or rgb.dtype != np.uint8 or
                act.shape != (n,) or act.dtype != np.uint8 or np.any(act > 2) or
                mask.shape != (n,) or mask.dtype != np.bool_ or
                episode['seed'].item() != row['seed'] or not episode['success'].item()):
                raise ValueError(f'Invalid episode arrays: {file}')
            frames.append(rgb)
            indices.append(np.maximum(np.flatnonzero(mask)[:, None] + np.arange(-3, 1), 0) + offset)
            labels.append(act[mask])
            offset += n
    return tuple(torch.from_numpy(np.concatenate(arr)).cuda() for arr in (frames, indices, labels))


def batches(split, order):
    rgb, history, labels = split
    for idx in order.split(BATCH):
        yield PixelPolicy.pixels(rgb[history[idx]]), labels[idx].long()


@torch.inference_mode()
def offline(model, split):
    model.eval()
    n = len(split[-1])
    loss, correct = 0., 0
    for pixels, target in batches(split, torch.arange(n, device='cuda')):
        logits = model(pixels)
        loss += float(cross_entropy(logits, target, reduction='sum'))
        correct += int((logits.argmax(1) == target).sum())
    return loss / n, correct / n


def rollout(path, seeds):
    act = callback(load_cpu(path))
    rows = []
    for seed in tqdm(seeds, desc=f'CPU rollout {path.stem}'):
        with Round(seed) as game:
            raw_return, latencies = 0., []
            for _ in range(CAP):
                frames = list(game.frames)
                history = np.stack([frames[0]] * (4 - len(frames)) + frames)
                started = perf_counter_ns()
                action = act(history)
                latencies.append((perf_counter_ns() - started) / 1e3)
                raw_return += game.step(action)
                if game.end:
                    break
            rows.append(dict(seed=seed, decisions=game.index, raw_return=raw_return,
                             elapsed_tics=game.tics_played, outcome=game.end or 'decision_cap',
                             goal=game.goal_tic is not None,
                             goal_tics=None if game.goal_tic is None else game.goal_tic - game.start_tic,
                             decision_us_p95=float(np.percentile(latencies, 95))))
    return rows


def checkpoint(model, name):
    path = OUTPUT / f'{name}.pt'
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
    return path


async def main():
    started = perf_counter()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name():
        raise RuntimeError('The authorized CUDA L4 is required')
    if digest(MANIFEST) != CORPUS_SHA:
        raise ValueError('Ready manifest digest mismatch')
    if subprocess.check_output(['git', '-C', str(CLONE), 'rev-parse', 'HEAD'], text=True).strip() != GIT_SHA:
        raise ValueError('Benchmark checkout mismatch')
    OUTPUT.mkdir(exist_ok=True)
    if (OUTPUT / 'config.json').exists():
        raise FileExistsError('Single-run directory already contains a config')
    config = dict(optimizer_seed=OPT_SEED, train_reset_interval=[76032, 76192],
                  offline_dev_reset_interval=[77000, 77032], online_dev_seeds=ONLINE,
                  preflight_seed=77048, online_cap=CAP, epochs=EPOCHS, batch_size=BATCH,
                  learning_rate=LR, optimizer='AdamW (default weight decay)',
                  selection='most native goals, then smallest mean pickup tics (failure=2100), then earliest epoch',
                  hardware=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                  python=sys.version.split()[0], versions={k: version(k) for k in ('torch', 'numpy', 'vizdoom', 'pillow')},
                  corpus_sha256=CORPUS_SHA, benchmark_commit=GIT_SHA,
                  source_sha256={p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name('pixel_policy.py'))})
    save_json(OUTPUT / 'config.json', config)
    torch.manual_seed(OPT_SEED)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    corpus = json.loads(MANIFEST.read_text())['episodes']
    train = load_split(corpus['train'], range(76032, 76192))
    dev = load_split(corpus['dev'], range(77000, 77032))
    model = PixelPolicy().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    rng = torch.Generator(device='cuda').manual_seed(OPT_SEED)
    history = qualia.table('tinydoom-e185e43-bc-training-v1', title='Pixel policy training and development')
    candidates, records, updates = [], [], 0
    for epoch in tqdm(range(1, EPOCHS[-1] + 1), desc='CUDA training epochs'):
        model.train()
        order = torch.randperm(len(train[-1]), generator=rng, device='cuda')
        train_loss = 0.
        for pixels, target in batches(train, order):
            before = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(model(pixels), target)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite CUDA training loss')
            optimizer.step()
            updates += 1
            train_loss += float(loss.detach()) * len(target)
            if updates == 1:
                if not all(bool(p.isfinite().all()) for p in model.parameters()):
                    raise FloatingPointError('Nonfinite weights after CUDA update')
                update_s = perf_counter() - before
                path = checkpoint(model, 'preflight')
                smoke = rollout(path, (77048,))
                save_json(OUTPUT / 'preflight.json', dict(step_seconds=update_s, loss=float(loss.detach()),
                          gradient_norm=float(norm), batch=len(target), cuda_samples_per_second=len(target)/update_s,
                          checkpoint_sha256=digest(path), online=smoke))
                print(f'Preflight passed: one CUDA update and one CPU episode; {update_s:.3f} s for update', flush=True)
        dev_loss, dev_acc = offline(model, dev)
        if not np.isfinite(dev_loss):
            raise FloatingPointError('Nonfinite development loss')
        row = dict(epoch=epoch, updates=updates, train_loss=train_loss / len(order),
                   dev_loss=dev_loss, dev_accuracy=dev_acc)
        if epoch in EPOCHS:
            path = checkpoint(model, f'epoch-{epoch:02d}')
            online = rollout(path, ONLINE)
            pick_times = [r['goal_tics'] if r['goal'] else 2100 for r in online]
            goals, mean = sum(r['goal'] for r in online), float(np.mean(pick_times))
            entry = dict(epoch=epoch, path=path.name, sha256=digest(path), online=online,
                         goals=goals, mean_capped_goal_tics=mean)
            candidates.append(entry)
            row.update(online_goals=goals, online_mean_capped_goal_tics=mean)
        records.append(row)
        save_json(OUTPUT / 'training_history.json', dict(metrics=records, candidates=candidates))
        monitor = {key: row[key] for key in ('epoch', 'updates', 'train_loss', 'dev_loss', 'dev_accuracy')}
        print(await history.write([monitor], row_ids=[f'epoch-{epoch}']), flush=True)
    selected = min(candidates, key=lambda r: (-r['goals'], r['mean_capped_goal_tics'], r['epoch']))
    shutil.copyfile(OUTPUT / selected['path'], OUTPUT / 'selected.pt')
    if digest(OUTPUT / 'selected.pt') != selected['sha256']:
        raise ValueError('Frozen checkpoint copy mismatch')
    load_cpu(OUTPUT / 'selected.pt')
    save_json(OUTPUT / 'frozen.json', dict(**selected, selected_file='selected.pt',
              config_sha256=digest(OUTPUT / 'config.json'), training_seconds=perf_counter() - started,
              history_sha256=digest(OUTPUT / 'training_history.json')))
    print(f'Checkpoint frozen: epoch={selected["epoch"]}, goals={selected["goals"]}/{len(ONLINE)}', flush=True)


if __name__ == '__main__':
    asyncio.run(main())
