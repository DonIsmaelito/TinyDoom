"""Collect fixed action forks under the MiniWorld renderer. Output is synthetic."""
from collections import deque
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import miniworld  # registers the environments
import numpy as np
from PIL import Image

ENV = 'MiniWorld-Maze-v0'
# Stored integers are in the order expected by the frozen Doom model.
ACTIONS = np.array([[0] * 10, [1, 1] + [0] * 8, [2, 2] + [0] * 8], dtype=np.int64)


def layout_id(world):
    # Canonical undirected wall segments in the floor plane, independent of creation order.
    edges = []
    for segment in world.wall_segs:
        ends = sorted(tuple(np.round(p[[0, 2]], 5)) for p in segment)
        edges.append(ends)
    return hashlib.sha256(np.asarray(sorted(edges), dtype='<f8').tobytes()).hexdigest()


def image(obs):
    return np.asarray(Image.fromarray(obs).resize((64, 64), Image.Resampling.BOX))


def pose(world):
    return np.append(world.agent.pos, world.agent.dir)


def collect(env, seed):
    world = env.unwrapped
    buttons = (world.actions.move_forward, world.actions.turn_left, world.actions.turn_right)
    rng = np.random.default_rng(seed)
    prefix = rng.choice(3, size=12, p=[.6, .2, .2])
    frames = np.zeros((3, 11, 64, 64, 3), dtype=np.uint8)
    poses = np.zeros((3, 11, 4))
    valid = np.zeros((3, 11), dtype=bool)
    stops = []
    for index, sequence in enumerate(ACTIONS):
        obs, _ = env.reset(seed=seed)
        layout = layout_id(world)
        prefix_hash = hashlib.sha256(obs.tobytes())
        context = deque([image(obs)], maxlen=4)
        for action in prefix:
            obs, _, terminal, truncated, _ = env.step(buttons[action])
            prefix_hash.update(obs.tobytes())
            context.append(image(obs))
            if terminal or truncated:
                if index:
                    raise RuntimeError(f'Prefix termination mismatch at {seed}')
                return layout, None
        anchor = (layout, prefix_hash.hexdigest(), pose(world).tobytes(), world.step_count)
        if index and anchor != reference:
            raise RuntimeError(f'Branch replay mismatch at {seed}')
        if index == 0:
            history = np.stack(context)
        reference = anchor
        frames[index, 0], poses[index, 0], valid[index, 0] = image(obs), pose(world), True
        stop = 'horizon'
        for step, action in enumerate(sequence, start=1):
            obs, _, terminal, truncated, _ = env.step(buttons[action])
            frames[index, step], poses[index, step], valid[index, step] = image(obs), pose(world), True
            if terminal or truncated:
                stop = 'terminated' if terminal else 'truncated'
                break
        stops.append(stop)
    return layout, dict(frames=frames, poses=poses, valid=valid, stops=stops, actions=ACTIONS,
                        history=history, history_actions=prefix[-3:])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--first-seed', type=int, required=True)
    p.add_argument('--count', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--verify-replay', action='store_true')
    args = p.parse_args()
    if args.count < 1 or args.first_seed < 0:
        p.error('Use a positive count and a nonnegative first seed.')
    args.out.mkdir(parents=True, exist_ok=False)
    env = gym.make(ENV, num_rows=5, num_cols=5, domain_rand=False, render_mode='rgb_array',
                   obs_width=80, obs_height=60)
    rows = []
    try:
        for seed in range(args.first_seed, args.first_seed + args.count):
            layout, data = collect(env, seed)
            if args.verify_replay:
                other_layout, other = collect(env, seed)
                if other_layout != layout or (other is None) != (data is None):
                    raise RuntimeError(f'Replay mismatch at {seed}')
                if data is not None and any(not np.array_equal(data[k], other[k]) for k in data):
                    raise RuntimeError(f'Frame or state mismatch at {seed}')
            row = dict(seed=seed, layout=layout, status='prefix_terminal')
            if data is not None:
                path = args.out / f'{seed}.npz'
                np.savez_compressed(path, **data)
                row.update(status='saved', sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            rows.append(row)
    finally:
        env.close()
    versions = {p: version(p) for p in ['miniworld', 'gymnasium', 'pyglet', 'numpy', 'Pillow']}
    (args.out/'manifest.json').write_text(json.dumps(dict(env=ENV, rows=rows, packages=versions,
        first_seed=args.first_seed, count=args.count, replay_checked=args.verify_replay), indent=2))
    print(f'{sum(r["status"] == "saved" for r in rows)}/{len(rows)} usable starts')


if __name__ == '__main__':
    main()
