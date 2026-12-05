"""Collect success-only BC routes and seal them after raw ViZDoom replay."""
import argparse
import asyncio
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
import vizdoom as vzd
from tqdm import tqdm

from route_teacher import (
    BENCHMARK, BUTTON_VECTORS, TICS, Maze, Navigator,
    make_game, privileged_game, read_frame, read_pose,
)

CHECKOUT = 'e185e43f3efd74424f5ba88aeb75225b09b16d67'
ROOT = BENCHMARK.parent
OUTPUT = ROOT / 'TinyDoom-research/results/live-policy-e185e43-corpus'
BLOCKS = {'train': range(76032, 76192), 'dev': range(77000, 77032)}
FLOORS = {'train': (100, 4000, 100), 'dev': (24, 800, 20)}  # goals, labels, each action
ACTION_NAMES = ['forward', 'left', 'right']
FRAME_SHAPE = (64, 64, 3)
TABLE = 'tinydoom-e185e43-teacher-v1'


def file_hash(path):
    with path.open('rb') as source:
        from hashlib import file_digest
        return file_digest(source, 'sha256').hexdigest()


def write_json(path, data):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def perturbations(seed):
    """Predetermined deviations, kept as context but excluded as labels."""
    if seed % 3:
        return {}
    rng = np.random.default_rng(seed + 620000)
    turn = int(rng.integers(1, 3))
    prefix = [turn] * int(rng.integers(2, 5)) + [0] * int(rng.integers(1, 4))
    interruption = [3 - turn] * int(rng.integers(2, 5))
    return dict(enumerate(prefix)) | dict(enumerate(interruption, start=24))


def outcome(game, rewards):
    done = bool(game.is_episode_finished())
    timeout = bool(done and game.is_episode_timeout_reached())
    goals = [i for i, value in enumerate(rewards) if value > 0.5]
    assert len(goals) <= 1 and not (goals and timeout), (goals, timeout)
    armor = game.get_game_variable(vzd.GameVariable.ARMOR)
    assert bool(goals) == bool(armor > 0), (goals, armor)
    return dict(done=done, timeout=timeout, success=bool(done and goals and not timeout),
                first_goal_decision=goals[0] if goals else None, terminal_armor=armor)


def run(seed, maze=None, replay=None, timeout_control=False):
    game = make_game(seed)
    try:
        game.new_episode()
        cap = game.get_episode_timeout() + game.get_episode_start_time() - game.get_episode_time()
        assert cap > 0 and not game.is_episode_finished()
        limit = (cap + TICS - 1) // TICS
        initial = read_pose(game)
        nav = Navigator(maze) if maze is not None else None
        disturbances = perturbations(seed) if nav is not None else {}
        frames, actions, rewards, mask = [], [], [], []
        for t in range(limit):
            if replay is not None:
                action, expert = int(replay['actions'][t]), bool(replay['expert_mask'][t])
            elif timeout_control:
                action, expert = 1, False
            elif t in disturbances:
                action, expert = disturbances[t], False
                nav.last_action = action
            else:
                action, expert = nav.choose(read_pose(game)), True
            frames.append(read_frame(game))
            actions.append(action)
            mask.append(expert)
            rewards.append(float(game.make_action(BUTTON_VECTORS[action], TICS)))
            if game.is_episode_finished():
                break
        data = dict(frames=np.stack(frames), actions=np.asarray(actions, dtype=np.uint8),
                    rewards=np.asarray(rewards, dtype=np.float64), expert_mask=np.asarray(mask, dtype=bool))
        status = outcome(game, rewards)
        assert status['done'], (seed, cap, status)
        if status['timeout']:
            assert len(actions) == limit, (len(actions), limit)
        return data, {'seed': seed, 'initial_pose': initial, 'decisions': len(actions),
                      'cap_decisions': limit, 'expert_decisions': sum(mask), **status}
    finally:
        game.close()


def digest_arrays(data, *names):
    digest = sha256()
    for name in names:
        digest.update(data[name].tobytes())
    return digest.hexdigest()


def capture_episode(output, split, seed, maze=None, timeout_control=False):
    data, row = run(seed, maze=maze, timeout_control=timeout_control)
    group = split if row['success'] else 'audit'
    path = output / group / f'{split}-{seed}.npz'
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data, seed=np.asarray(seed, dtype=np.int64),
                        success=np.asarray(row['success'], dtype=bool), timeout=np.asarray(row['timeout'], dtype=bool))
    row.update(split=split, path=str(path.relative_to(output)), sha256=file_hash(path),
               initial_rgb_sha256=sha256(data['frames'][0].tobytes()).hexdigest(),
               trajectory_sha256=digest_arrays(data, 'frames', 'actions', 'rewards'),
               labeled_action_counts=np.bincount(data['actions'][data['expert_mask']], minlength=3).tolist())
    return row


def audit_episode(output, row):
    path = output / row['path']
    assert file_hash(path) == row['sha256'], path
    with np.load(path, allow_pickle=False) as payload:
        data = {name: payload[name] for name in payload.files}
    n = row['decisions']
    assert data['frames'].shape == (n, *FRAME_SHAPE) and data['frames'].dtype == np.uint8, path
    assert data['actions'].shape == (n,) and data['actions'].dtype == np.uint8 and data['actions'].max() < 3, path
    assert data['expert_mask'].shape == (n,) and data['expert_mask'].dtype == bool, path
    assert data['rewards'].shape == (n,) and data['rewards'].dtype == np.float64, path
    assert int(data['seed']) == row['seed'] and bool(data['success']) == row['success'], path
    assert bool(data['timeout']) == row['timeout'] and np.isfinite(data['rewards']).all(), path
    expected_mask = np.ones(n, dtype=bool)
    if row['split'] == 'audit-control':
        expected_mask[:] = False
    else:
        for t, action in perturbations(row['seed']).items():
            if t < n:
                expected_mask[t] = False
                assert data['actions'][t] == action, (path, t)
    assert np.array_equal(data['expert_mask'], expected_mask), path
    assert int(data['expert_mask'].sum()) == row['expert_decisions'], path
    assert np.bincount(data['actions'][expected_mask], minlength=3).tolist() == row['labeled_action_counts'], path
    assert sha256(data['frames'][0].tobytes()).hexdigest() == row['initial_rgb_sha256'], path
    assert digest_arrays(data, 'frames', 'actions', 'rewards') == row['trajectory_sha256'], path
    replay_data, replay_row = run(row['seed'], replay=data)
    for name, array in replay_data.items():
        assert np.array_equal(array, data[name]), (path, name)
    assert all(row[key] == value for key, value in replay_row.items()), path
    row['replay_verified'] = True


def summarize(rows, split):
    attempted = [row for row in rows if row['split'] == split]
    retained = [row for row in attempted if row['success']]
    lengths = [row['decisions'] for row in retained]
    counts = np.asarray([row['labeled_action_counts'] for row in retained], dtype=int).reshape(-1, 3)
    seen = Counter(row['initial_rgb_sha256'] for row in retained)
    goal_count, labels = len(retained), int(counts.sum())
    return dict(split=split, attempts=len(attempted), successful_episodes=goal_count,
                retained_decisions=labels, distinct_seeds=len({row['seed'] for row in retained}),
                goal_rate=goal_count / len(attempted), action_label_counts=counts.sum(axis=0).tolist(),
                retained_total_decisions=sum(lengths), unique_start_frames=len(seen),
                distinct_trajectories=len({row['trajectory_sha256'] for row in retained}),
                length_decisions=dict(min=min(lengths), median=float(np.median(lengths)), max=max(lengths)) if lengths else None,
                retained_perturbed_episodes=sum(row['expert_decisions'] < row['decisions'] for row in retained),
                timeout_failures=sum(row['timeout'] for row in attempted),
                other_failures=sum(not (row['success'] or row['timeout']) for row in attempted))


def summarize_protocol():
    sources = [BENCHMARK / 'collect.py', BENCHMARK / 'data.py',
               Path(__file__).resolve(), Path(__file__).with_name('route_teacher.py').resolve()]
    scenario = Path(vzd.scenarios_path)
    actual_checkout = subprocess.check_output(['git', '-C', str(BENCHMARK), 'rev-parse', 'HEAD'], text=True).strip()
    if actual_checkout != CHECKOUT:
        raise ValueError(f'Wrong benchmark revision: {actual_checkout}')
    return dict(checkout=CHECKOUT, vizdoom=version('vizdoom'), pillow=version('pillow'), numpy=version('numpy'),
                source_sha256={str(path.relative_to(ROOT)): file_hash(path) for path in sources},
                scenario_sha256={name: file_hash(scenario / name) for name in ('my_way_home.cfg', 'my_way_home.wad')},
                actions=ACTION_NAMES, frame_size=list(FRAME_SHAPE), tics_per_decision=TICS,
                frame_convention='frames[t] is pre-action RGB, frames[t+1] is its result if nonterminal; no terminal frame',
                context_convention='indices max(0,t-3), max(0,t-2), max(0,t-1), t, repeating the initial real frame at reset',
                expert_mask_convention='Train only where true on successful episodes; no deliberate deviations are labels',
                goal_convention='native non-timeout termination after reward > 0.5 and armor pickup; goal reward may precede termination',
                seed_schedule={key: [value.start, value.stop] for key, value in BLOCKS.items()},
                floors={key: dict(min_seeds=value[0], min_labels=value[1], min_each_action=value[2])
                        for key, value in FLOORS.items()})


async def record_evidence(summaries):
    import qualia

    fields = ('split', 'attempts', 'successful_episodes', 'retained_decisions', 'distinct_seeds', 'goal_rate')
    records = [{key: row[key] for key in fields} for row in summaries]
    table = qualia.table(TABLE, title='Privileged route teacher coverage')
    receipt = await table.write(records, row_ids=[row['split'] for row in records])
    print('Evidence receipt:', receipt, flush=True)


def collect(output, smoke=False):
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f'Output must be empty: {output}')
    protocol = summarize_protocol()
    pilot_game = privileged_game(76000)
    try:
        pilot_game.new_episode()
        maze = Maze(pilot_game.get_state())
    finally:
        pilot_game.close()
    schedule = {'scout': [76000, 76002]} if smoke else BLOCKS
    attempted = [('audit-control', 76008, True)]
    attempted += [(split, seed, False) for split, seeds in schedule.items() for seed in seeds]
    audits = []
    with (output / 'attempts.jsonl').open('x') as log:
        for split, seed, timeout_control in tqdm(attempted, desc='Recording native episodes'):
            row = capture_episode(output, split, seed, maze=None if timeout_control else maze,
                                  timeout_control=timeout_control)
            if timeout_control:
                assert row['timeout'] and not row['success']
            log.write(json.dumps(row) + '\n')
            log.flush()
            audits.append(row)
    for row in tqdm(audits, desc='Replaying every saved episode'):
        audit_episode(output, row)
    summaries = [summarize(audits, split) for split in schedule]
    print('Corpus summaries:', summaries, flush=True)
    sections = {split: [row for row in audits if row['split'] == split and row['success']] for split in schedule}
    passed = True
    if not smoke:
        for row in summaries:
            min_seeds, min_labels, min_each = FLOORS[row['split']]
            passed &= (row['distinct_seeds'] >= min_seeds and row['retained_decisions'] >= min_labels
                       and min(row['action_label_counts']) >= min_each)
        train_seeds = {row['seed'] for row in sections['train']}
        dev_seeds = {row['seed'] for row in sections['dev']}
        assert not train_seeds & dev_seeds
    else:
        assert len(sections['scout']) == 2 and any(not row['success'] for row in audits)
    cross_split = {}
    if not smoke:
        for field in ('initial_rgb_sha256', 'trajectory_sha256'):
            overlap = {row[field] for row in sections['train']} & {row[field] for row in sections['dev']}
            cross_split[field] = len(overlap)
        passed &= cross_split['trajectory_sha256'] == 0
    manifest = dict(status='ready' if passed else 'below_floor', schema_version=1, protocol=protocol,
                    summaries=summaries, verified_episodes=len(audits), cross_split_overlap=cross_split,
                    wall_seconds=round(time.monotonic() - started, 3),
                    files_bytes=sum((output / row['path']).stat().st_size for row in audits),
                    episodes=sections, audit_file='audited-episodes.json', attempt_log='attempts.jsonl')
    write_json(output / 'audited-episodes.json', audits)
    write_json(output / ('ready.json' if passed else 'below-floor.json'), manifest)
    if not smoke:
        asyncio.run(record_evidence(summaries))
    print(f'Status: {manifest["status"]}; verified {len(audits)}; overlap {cross_split}; elapsed {manifest["wall_seconds"]} s', flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        with TemporaryDirectory(prefix='tinydoom-routes-') as output:
            assert collect(Path(output), smoke=True)
    elif not collect(args.output.resolve()):
        raise SystemExit('Corpus did not pass the prespecified floors; no ready manifest was written')


if __name__ == '__main__':
    main()
