"""Compare frozen play with geometry-teacher takeover on new development starts."""
import argparse
import asyncio
from collections import deque
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from tqdm import tqdm
import vizdoom as vzd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLONE = ROOT / 'TinyDoom-live-benchmark'
BENCHMARK = CLONE / 'TinyDoom-research/live_handoff/benchmark'
CHECKPOINT = ROOT / 'TinyDoom-research/results/live-policy-e185e43/selected.pt'
CAP, WINDOW, RADIUS, LAST_FLAG = 96, 12, 24.0, 72
CELLS = tuple(product(('scripted', 'uniform'), (12, 64, 160, 320, 450), (0, 70)))
PLAN = [(78100 + i, *cell) for i, cell in enumerate(CELLS)]
REVISION = 'e185e43f3efd74424f5ba88aeb75225b09b16d67'
PINNED = {
    CHECKPOINT: '2bf455d489aec52b164ca07ff04f2ab6737b6023bcadb8a5013cbb529724be62',
    HERE / 'pixel_policy.py': 'e56eff554b46600777220e70bfee798e9058d85488cb4fac307e8e8def77bff7',
    BENCHMARK / 'environment.py': '78f4eecdc7daa27c97e1e89f807a939f585deb5a59547a8915a5f22493107d13',
    BENCHMARK / 'record.py': '87bc6e1044ed3f43978d630f9137b9672c1f7c1b503a08439caca1a1cdba894c',
}

sys.path.insert(0, str(BENCHMARK))
from environment import ReplayError, replay, read_pose
from pixel_policy import make_policy
from record import record
from route_teacher import Maze, Navigator, privileged_game


def hash_bytes(data):
    return sha256(data).hexdigest()


def hash_file(path):
    return hash_bytes(path.read_bytes())


def provenance(plan):
    git = ['git', '-C', str(CLONE)]
    head = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()
    if head != REVISION:
        raise ReplayError(f'Unexpected benchmark revision: {head}')
    subprocess.run([*git, 'diff', '--exit-code', 'HEAD', '--', 'collect.py',
                    'TinyDoom-research/live_handoff/benchmark'], check=True, stdout=subprocess.DEVNULL)
    observed = {path: hash_file(path) for path in PINNED}
    if observed != PINNED:
        raise ReplayError('Frozen checkpoint, adapter or evaluator hash mismatch')
    for path in (Path(__file__), HERE / 'route_teacher.py', HERE / 'recovery-pilot-protocol.md',
                 CLONE / 'collect.py', *(Path(vzd.scenarios_path) / name for name in
                                        ('my_way_home.cfg', 'my_way_home.wad'))):
        observed[path] = hash_file(path)
    return {'revision': head, 'vizdoom': vzd.__version__, 'schedule': plan, 'decision_cap': CAP,
            'window': WINDOW, 'radius': RADIUS, 'last_flag_decision': LAST_FLAG,
            'sha256': {os.path.relpath(path, ROOT) if path.is_relative_to(ROOT) else path.name: value
                       for path, value in observed.items()}}


def stalled(positions):
    return len(positions) == WINDOW + 1 and max(
        math.dist(positions[0], xy) for xy in positions) <= RADIUS


def decision(game, callback, when, *, history=None):
    started = time.perf_counter_ns()
    action = callback(history)
    when.append((time.perf_counter_ns() - started) / 1_000)
    reward = game.step(action)
    return action, reward


def trace_result(game, actions, rewards, timings, start_tic):
    return {'actions': actions, 'rewards': rewards, 'selection_us': timings,
            'decisions': len(actions), 'elapsed_tics': game.tic - start_tic,
            'goal_tic': game.goal_tic, 'pickup': game.goal_tic is not None,
            'stop': game.end or 'decision_cap'}


def frozen_rollout(row, fixture_dir):
    actions, rewards, timings = [], [], []
    callback = make_policy()
    flag = None
    with replay(row, fixture_dir) as game:
        start_tic = game.tic
        positions = deque([read_pose(game.game)[:2]], maxlen=WINDOW + 1)
        for taken in range(CAP):
            if game.end:
                break
            history = game.history()
            if flag is None and taken <= LAST_FLAG and game.goal_tic is None and stalled(positions):
                flag = (taken, history.copy(), game.labels(), tuple(read_pose(game.game)))
            action, reward = decision(game, callback, timings, history=history)
            actions.append(action)
            rewards.append(reward)
            if not game.end and flag is None and taken < LAST_FLAG:
                positions.append(read_pose(game.game)[:2])
        return trace_result(game, actions, rewards, timings, start_tic), flag


def teacher_rollout(row, fixture_dir, baseline, flag, maze):
    taken, reference, labels, pose = flag
    actions, rewards, timings, histories = [], [], [], []
    nav = Navigator(maze)
    with replay(row, fixture_dir) as game:
        for action, expected_reward in zip(baseline['actions'][:taken], baseline['rewards'][:taken], strict=True):
            reward = game.step(action)
            if game.end or reward != expected_reward:
                raise ReplayError(f"Frozen prefix terminal or reward mismatch: seed {row['seed']}")
        if (game.labels() != labels or game.goal_tic is not None or tuple(read_pose(game.game)) != pose
                or not np.array_equal(game.history(), reference)):
            raise ReplayError(f"Flag state mismatch: seed {row['seed']}")
        start_tic = game.tic
        for _ in range(CAP - taken):
            if game.end:
                break
            histories.append(game.history())
            pose_now = read_pose(game.game)
            action, reward = decision(game, nav.choose, timings, history=pose_now)
            actions.append(action)
            rewards.append(reward)
        return trace_result(game, actions, rewards, timings, start_tic), np.stack(histories)


def evaluate_episode(row, fixture_dir, labels_dir, maze):
    result = {key: row[key] for key in ('seed', 'driver', 'planned_release_limit', 'idle_decisions', 'status')}
    result.update(flag=None, frozen=None, teacher=None)
    if row['status'] == 'replay_mismatch':
        raise ReplayError(row['error'])
    if row['status'] != 'usable':
        return result
    frozen, flag = frozen_rollout(row, fixture_dir)
    result['frozen'] = frozen
    if flag is not None:
        taken, frames, timing, _ = flag
        teacher, histories = teacher_rollout(row, fixture_dir, frozen, flag, maze)
        file = labels_dir / f"teacher-{row['seed']}.npz"
        np.savez_compressed(file, rgb=histories, action=np.asarray(teacher['actions'], dtype=np.uint8),
                            successful=np.bool_(teacher['pickup']))
        result.update(teacher=teacher, flag={'decision': taken, 'budget': CAP - taken,
                      'timing': timing, 'rgb_sha256': hash_bytes(frames.tobytes())},
                      labels={'file': file.name, 'sha256': hash_file(file)})
    return result


def table_row(episode):
    flag, teacher, frozen = [episode[key] for key in ('flag', 'teacher', 'frozen')]
    return {**{key: episode[key] for key in ('seed', 'driver', 'planned_release_limit', 'idle_decisions', 'status')},
            'flagged': flag is not None, 'flag_decision': flag['decision'] if flag else None,
            'branch_budget': flag['budget'] if flag else None,
            'frozen_pickup': frozen['pickup'] if frozen else None,
            'frozen_stop': frozen['stop'] if frozen else None,
            'teacher_pickup': teacher['pickup'] if teacher else None,
            'teacher_stop': teacher['stop'] if teacher else None,
            'paired_pickup_delta': int(teacher['pickup']) - int(frozen['pickup']) if teacher else None,
            'teacher_labels': teacher['decisions'] if teacher else 0,
            'successful_teacher_labels': teacher['decisions'] if teacher and teacher['pickup'] else 0}


def summarize(episodes, wall_seconds, available_seeds, error):
    rows = [table_row(episode) for episode in episodes]
    paired = [row for row in rows if row['flagged']]
    teacher_only = sum(row['paired_pickup_delta'] == 1 for row in paired)
    frozen_only = sum(row['paired_pickup_delta'] == -1 for row in paired)
    positive = [row for row in paired if row['teacher_pickup']]
    n_labels = sum(row['successful_teacher_labels'] for row in positive)
    drivers = {row['driver'] for row in positive}
    timing_us = {}
    for method in ('frozen', 'teacher', 'frozen_matched_tail'):
        series = [episode[method]['selection_us'] for episode in episodes if episode.get(method)] if method != 'frozen_matched_tail' else [
            episode['frozen']['selection_us'][episode['flag']['decision']:] for episode in episodes if episode['flag']]
        pooled = [value for values in series for value in values]
        timing_us[method] = dict(zip(('median', 'p95'), map(float, np.percentile(pooled, [50, 95])))) if pooled else None
    return dict(scheduled=available_seeds, completed=len(rows), usable=sum(row['status'] == 'usable' for row in rows),
                missing_by_reason={status: sum(row['status'] == status for row in rows)
                                   for status in ('terminal_before_release', 'terminal_during_delay')},
                flagged=len(paired), frozen_all_pickups=sum(row['frozen_pickup'] is True for row in rows),
                frozen_paired_pickups=sum(row['frozen_pickup'] for row in paired),
                teacher_paired_pickups=len(positive), teacher_only=teacher_only, frozen_only=frozen_only,
                both=sum(row['teacher_pickup'] and row['frozen_pickup'] for row in paired),
                neither=sum(not row['teacher_pickup'] and not row['frozen_pickup'] for row in paired),
                successful_teacher_labels=n_labels, teacher_labels=sum(row['teacher_labels'] for row in paired),
                successful_label_drivers=sorted(drivers), timing_us=timing_us, wall_seconds=wall_seconds,
                error=error, advance=(error is None and available_seeds == len(PLAN) and teacher_only >= 4
                                     and teacher_only > frozen_only and n_labels >= 128 and len(drivers) == 2))


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2) + '\n')


async def publish(episodes):
    import qualia
    rows = [table_row(episode) for episode in episodes]
    table = qualia.table('my-way-home-stall-recovery-dev-v1', title='Paired stalled-handoff recovery on fresh development seeds')
    receipt = await table.write(rows, row_ids=[f"seed-{row['seed']}" for row in rows])
    print('TABLE RECEIPT:', receipt, flush=True)


def main(out, smoke):
    start = time.monotonic()
    plan = PLAN[:1] if smoke else PLAN
    metadata = provenance(plan)
    os.environ['TINYDOOM_POLICY_CHECKPOINT'] = str(CHECKPOINT)
    make_policy()
    scout = privileged_game(76000)
    try:
        scout.new_episode()
        maze = Maze(scout.get_state())
    finally:
        scout.close()
    out.mkdir(parents=True, exist_ok=False)
    fixtures, labels_dir = out / 'fixtures', out / 'labels'
    fixtures.mkdir()
    labels_dir.mkdir()
    write_json(out / 'provenance.json', metadata)
    rows, episodes, error = [], [], None
    with (out / 'episodes.jsonl').open('w') as log:
        for setup in tqdm(plan, desc='Paired handoff probes'):
            if time.monotonic() - start > 540:
                error = 'Pilot time budget reached before next episode'
                break
            row = record(fixtures, *setup)
            rows.append(row)
            try:
                episode = evaluate_episode(row, fixtures, labels_dir, maze)
            except ReplayError as exc:
                error = f'Seed {row["seed"]}: {exc}'
                break
            episodes.append(episode)
            log.write(json.dumps(episode) + '\n')
            log.flush()
    raw = (json.dumps(dict(schema=1, vizdoom=vzd.__version__, anchors=rows), separators=(',', ':')) + '\n').encode()
    (fixtures / 'manifest.json').write_bytes(raw)
    (fixtures / 'manifest.sha256').write_text(f'{hash_bytes(raw)}  manifest.json\n')
    summary = summarize(episodes, time.monotonic() - start, len(plan), error)
    write_json(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    if episodes and not smoke:
        asyncio.run(publish(episodes))
    if error:
        raise SystemExit(error)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--smoke', action='store_true', help='First scheduled seed only; no knowledge-table write')
    args = parser.parse_args()
    main(args.output, args.smoke)
