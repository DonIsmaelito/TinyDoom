"""Check saved stalled-handoff labels against fresh simulator replays."""
import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm
import qualia

from probe_stall_recovery import CAP, LAST_FLAG, PLAN, RADIUS, WINDOW, hash_bytes, hash_file, replay, summarize, table_row
from environment import load_manifest, read_pose


def check_branch(game, result, label_histories=None):
    start_tic = game.tic
    xy, eligible = [], []
    for i, (action, expected) in enumerate(zip(result['actions'], result['rewards'], strict=True)):
        assert game.end is None
        if label_histories is not None:
            np.testing.assert_array_equal(label_histories[i], game.history())
        else:
            xy.append(read_pose(game.game)[:2])
            if WINDOW <= i <= LAST_FLAG and game.goal_tic is None:
                trailing = np.asarray(xy[-WINDOW - 1:])
                if np.all(np.sum((trailing - trailing[0])**2, axis=1) <= RADIUS**2):
                    eligible.append(i)
        assert game.step(action) == expected
    assert result['decisions'] == len(result['actions'])
    assert result['elapsed_tics'] == game.tic - start_tic
    assert result['stop'] == (game.end or 'decision_cap')
    assert result['goal_tic'] == game.goal_tic
    assert result['pickup'] == (game.goal_tic is not None)
    return eligible[0] if eligible else None


async def verify(out):
    fixture_dir = out / 'fixtures'
    anchors = load_manifest(fixture_dir / 'manifest.json')['anchors']
    episodes = [json.loads(line) for line in (out / 'episodes.jsonl').read_text().splitlines()]
    summary = json.loads((out / 'summary.json').read_text())
    assert len(anchors) == len(episodes) == len(PLAN)
    assert summary['error'] is None
    assert summary == summarize(episodes, summary['wall_seconds'], len(PLAN), None)
    for episode, anchor, setup in tqdm(zip(episodes, anchors, PLAN, strict=True), total=len(PLAN), desc='Verifying saved episodes'):
        seed, driver, release, idle = setup
        for source in (episode, anchor):
            assert (source['seed'], source['driver'], source['planned_release_limit'], source['idle_decisions']) == setup
        assert episode['status'] == anchor['status']
        if anchor['status'] != 'usable':
            assert episode['frozen'] is episode['teacher'] is episode['flag'] is None
            continue
        frozen, flag, teacher = [episode[key] for key in ('frozen', 'flag', 'teacher')]
        with replay(anchor, fixture_dir) as game:
            assert check_branch(game, frozen) == (flag['decision'] if flag else None)
        assert frozen['decisions'] <= CAP
        if flag is None:
            assert teacher is None
            continue
        assert teacher['decisions'] <= flag['budget'] == CAP - flag['decision']
        path = out / 'labels' / episode['labels']['file']
        assert hash_file(path) == episode['labels']['sha256']
        with replay(anchor, fixture_dir) as game, np.load(path, allow_pickle=False) as labels:
            for action in frozen['actions'][:flag['decision']]:
                game.step(action)
            assert game.labels() == flag['timing']
            assert hash_bytes(game.history().tobytes()) == flag['rgb_sha256']
            images = labels['rgb']
            assert images.dtype == np.uint8 and images.shape == (teacher['decisions'], 4, 64, 64, 3)
            assert labels['action'].dtype == np.uint8
            np.testing.assert_array_equal(labels['action'], teacher['actions'])
            assert bool(labels['successful']) == teacher['pickup']
            check_branch(game, teacher, images)
    table = qualia.table('my-way-home-stall-recovery-dev-v1')
    captured = await table.read()
    assert sorted(captured['rows'], key=lambda row: row['seed']) == [table_row(e) for e in episodes]
    timings = summary['timing_us']
    matched_tail_selection_us = [timings[method][key] for method in ('frozen_matched_tail', 'teacher') for key in ('median', 'p95')]
    receipt = await qualia.add_evidence('matched_tail_selection_us', description='Pooled callback-only selection time in microseconds on matched flagged tails, ordered [frozen median, frozen p95, geometry teacher median, geometry teacher p95]')
    print('TIMING RECEIPT:', receipt, flush=True)
    print('Verified all saved branch rewards, label pixels, terminal states, and runtime rows.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    asyncio.run(verify(parser.parse_args().output))
