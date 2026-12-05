"""Freeze new schedules and verify one matched CPU update on real training labels."""
import argparse
import asyncio
from collections import Counter
import io
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import qualia
import torch
from torch.nn import functional as F
from tqdm import tqdm

from benchmark_native_deadline import CELLS, OUT as PREVIOUS, Maze, Navigator, privileged_game, read_pose
from environment import Round
from memory_policy import MemoryPolicy
from probe_stall_recovery import ROOT, hash_bytes, hash_file, provenance, record, replay

HERE = Path(__file__).resolve().parent
DEFAULT = ROOT / 'TinyDoom-research/results/live-policy-memory-smoke-v1'
SMOKE_INDICES = (0, 1, 10, 11)
PER_EPISODE = 8


def schedule(first_seed, repeats):
    return [(first_seed + index, *CELLS[index % len(CELLS)]) for index in range(repeats * len(CELLS))]


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + '\n')


def freeze(output):
    train, dev = schedule(81200, 10), schedule(82200, 5)
    prior = json.loads((PREVIOUS / 'freeze.json').read_text())['schedule']
    unique = [row[0] for row in train + dev + prior]
    assert len(unique) == len(set(unique))
    for rows, repeats in [(train, 10), (dev, 5)]:
        assert Counter(row[1:] for row in rows) == dict.fromkeys(CELLS, repeats)
    metadata = provenance(train)
    metadata.pop('schedule')
    for key in ('decision_cap', 'window', 'radius', 'last_flag_decision'):
        metadata.pop(key)
    metadata['sha256'].update({str(path.relative_to(ROOT)): hash_file(path) for path in
                              (Path(__file__).resolve(), HERE/'memory_policy.py', HERE/'memory-comparison-protocol.md')})
    metadata.update(training_schedule=train, development_schedule=dev, training_init_seeds=[0, 1],
                    smoke_indices=SMOKE_INDICES, smoke_targets_per_episode=PER_EPISODE,
                    smoke_optimizer={'name': 'Adam', 'lr': 0.001, 'updates_per_arm': 1, 'init_seed': 0},
                    termination='first armor pickup or native termination', device='cpu')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'freeze.json', metadata)
    return train


def collect(output, spec, maze):
    fixtures = output/'fixtures'
    row = record(fixtures, *spec)
    write_json(fixtures/f"{row['seed']}.json", row)
    if row['status'] == 'replay_mismatch':
        raise ValueError(f"Replay mismatch at {row['seed']}")
    report = dict(seed=row['seed'], driver=row['driver'], idle_decisions=row['idle_decisions'], status=row['status'])
    if row['status'] != 'usable':
        return report, None
    with replay(row, fixtures) as anchor:
        expected = anchor.history()
        anchor_state = anchor.labels()
    with Round(row['seed']) as game:
        frames = [game.frames[-1].copy()]
        for buttons in row['prefix']:
            game.advance(buttons)
            assert not game.end
            frames.append(game.frames[-1].copy())
        np.testing.assert_array_equal(np.stack(frames[-4:]), expected)
        assert game.labels() == anchor_state
        takeover = game.index
        actions, ticks = [], []
        teacher = Navigator(maze)
        while not game.end and game.goal_tic is None:
            action = teacher.choose(read_pose(game.game))
            assert len(frames) - 1 == game.index == takeover + len(actions)
            actions.append(action)
            ticks.append(game.tic)
            game.step(action)
            if not game.end and game.goal_tic is None:
                frames.append(game.frames[-1].copy())
        outcome, first_pickup = game.end, game.goal_tic
    target = np.asarray(actions, dtype=np.int64)
    rgb = np.stack(frames)
    assert len(rgb) == takeover + len(target) and np.isin(target, [0, 1, 2]).all()
    with replay(row, fixtures) as game:
        for offset, action in enumerate(target):
            assert game.tic == ticks[offset] and game.index == takeover + offset
            np.testing.assert_array_equal(game.frames[-1], rgb[takeover + offset])
            game.step(int(action))
        assert (game.end, game.goal_tic) == (outcome, first_pickup)
    path = output/f"teacher-{row['seed']}.npz"
    np.savez_compressed(path, rgb=rgb, target=target, takeover=np.int64(takeover), target_tic=ticks)
    with np.load(path, allow_pickle=False) as saved:
        example = tuple(torch.from_numpy(saved[key]) for key in ('rgb', 'target')) + (int(saved['takeover']),)
    report.update(teacher_labels=len(target), pickup_tic=first_pickup, path=path.name, sha256=hash_file(path))
    return report, example


def logits_for(model, rgb, start, count, arm):
    if arm == 'four':
        windows = rgb[start-3:start+count].unfold(0, 4, 1).movedim(-1, 1)
        scores, _ = model(windows)
        return scores[:, -1]
    with torch.no_grad():
        _, state = model(rgb[:start].unsqueeze(0))
    scores, _ = model(rgb[start:start+count].unsqueeze(0), state)
    return scores[0]


def one_step(batch, arm):
    torch.manual_seed(0)
    model = MemoryPolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    initial = torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()
    started = perf_counter()
    logits = torch.cat([logits_for(model, rgb, start, len(target), arm) for rgb, target, start in batch])
    targets = torch.cat([target for _, target, _ in batch])
    assert logits.shape == (len(targets), 3)
    loss = F.cross_entropy(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [p.grad for p in model.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    norm = torch.linalg.vector_norm(torch.cat([g.flatten() for g in gradients]))
    assert norm > 0
    optimizer.step()
    elapsed = perf_counter() - started
    final = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
    assert torch.isfinite(final).all() and not torch.equal(initial, final)
    checkpoint = io.BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    reloaded = MemoryPolicy()
    reloaded.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
    rgb, target, start = batch[0]
    with torch.no_grad():
        torch.testing.assert_close(logits_for(model, rgb, start, len(target), arm),
                                   logits_for(reloaded, rgb, start, len(target), arm), atol=0, rtol=0)
    return dict(arm=arm, episodes=len(batch), labels=len(targets), loss=float(loss.detach()),
                grad_norm=float(norm), step_wall_seconds=elapsed, reload_exact=True,
                target_sha256=hash_bytes(targets.numpy().tobytes()))


async def main(output):
    torch.set_num_threads(1)
    train = freeze(output)
    (output/'fixtures').mkdir()
    here = Path.cwd()
    os.chdir(output)
    try:
        scout = privileged_game(train[0][0])
        try:
            maze = Maze(scout.get_state())
        finally:
            scout.close()
        collected = [collect(output, train[i], maze) for i in tqdm(SMOKE_INDICES, desc='Real teacher replays')]
    finally:
        os.chdir(here)
    episodes = [row for row, _ in collected]
    write_json(output/'collection.json', episodes)
    batch = [(rgb, target[:PER_EPISODE], start) for _, sample in collected if sample is not None
             for rgb, target, start in [sample] if len(target) >= PER_EPISODE]
    assert len(batch) == len(SMOKE_INDICES), 'Each prespecified smoke candidate must supply eight legal labels'
    rows = [one_step(batch, arm) for arm in ('four', 'continuous')]
    assert rows[0]['target_sha256'] == rows[1]['target_sha256']
    write_json(output/'smoke.json', rows)
    print(json.dumps(dict(episodes=episodes, arms=rows), indent=2), flush=True)
    table = qualia.table('tinydoom-memory-minibatch-smoke-v1', title='Matched CPU updates on real teacher labels')
    print(await table.write(rows, row_ids=[row['arm'] for row in rows]), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    asyncio.run(main(parser.parse_args().output.resolve()))
