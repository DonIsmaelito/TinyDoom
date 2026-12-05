"""Independently replay recovery traces and seal eligible supervision."""
import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from collect_recovery_continuation import COLLECTION, DEVELOPMENT, PROTOCOL
from probe_stall_recovery import CAP, HERE, LAST_FLAG, WINDOW, hash_bytes, hash_file, provenance, replay, table_row, write_json
from environment import Round, TICS, action_buttons, load_manifest
from verify_stall_recovery import check_branch


def read_json(path):
    return json.loads(path.read_text())


def check_missing(anchor):
    status = anchor['status']
    assert status in {'terminal_before_release', 'terminal_during_delay'}
    assert len(anchor['prefix']) <= anchor['planned_release_limit'] + anchor['idle_decisions']
    with Round(anchor['seed']) as game:
        for vector in anchor['prefix']:
            game.advance(vector)
        assert game.end is not None and game.labels() == anchor['anchor']
        release = anchor['release_index']
        if status == 'terminal_before_release':
            assert release == len(anchor['prefix']) <= anchor['planned_release_limit']
        else:
            assert release == anchor['planned_release_limit'] < len(anchor['prefix'])
            assert all(tuple(vec) == (0, 0, 0) for vec in anchor['prefix'][release:])


def check_trace(trace, cap):
    assert 1 <= trace['decisions'] == len(trace['actions']) <= cap
    assert trace['stop'] != 'decision_cap' or trace['decisions'] == cap
    for action in trace['actions']:
        action_buttons(action)


def check_label_file(out, episode, anchor):
    frozen, flag, teacher = (episode[k] for k in ('frozen', 'flag', 'teacher'))
    fixtures = out / 'fixtures'
    check_trace(frozen, CAP)
    with replay(anchor, fixtures) as game:
        assert check_branch(game, frozen) == (flag['decision'] if flag else None)
    if flag is None:
        assert teacher is None and 'labels' not in episode
        return None, np.zeros(3, dtype=int)
    taken = flag['decision']
    assert WINDOW <= taken <= LAST_FLAG and flag['budget'] == CAP - taken
    check_trace(teacher, flag['budget'])
    label = episode['labels']
    assert label['file'] == f"teacher-{episode['seed']}.npz"
    path = out / 'labels' / label['file']
    assert hash_file(path) == label['sha256']
    with replay(anchor, fixtures) as game, np.load(path, allow_pickle=False) as npz:
        for action in frozen['actions'][:taken]:
            game.step(action)
        assert game.goal_tic is None and game.labels() == flag['timing']
        assert hash_bytes(game.history().tobytes()) == flag['rgb_sha256']
        rgb, actions, success = (npz[k] for k in ('rgb', 'action', 'successful'))
        assert rgb.dtype == np.uint8 and rgb.shape == (teacher['decisions'], 4, 64, 64, 3)
        assert actions.dtype == np.uint8 and actions.shape == (teacher['decisions'],)
        assert np.all(actions < 3)
        assert success.shape == () and success.dtype == np.bool_ and success.item() == teacher['pickup']
        np.testing.assert_array_equal(actions, teacher['actions'])
        start_tic = game.tic
        check_branch(game, teacher, rgb)
    if not teacher['pickup']:
        return None, np.zeros(3, dtype=int)
    eligible = (teacher['goal_tic'] - start_tic + TICS - 1) // TICS
    assert 1 <= eligible <= len(actions)
    counts = np.bincount(actions[:eligible], minlength=3)
    return {**label, 'seed': episode['seed'], 'driver': episode['driver'],
            'eligible': eligible, 'actions': counts.tolist()}, counts


def verify(out, smoke):
    meta = read_json(out / 'provenance.json')
    plan = COLLECTION[:1] if smoke else COLLECTION
    assert meta['smoke_only'] == smoke
    expected_meta = provenance(plan)
    expected_meta['schedule'] = [list(row) for row in plan]
    assert all(meta[key] == value for key, value in expected_meta.items())
    assert meta['reserved_development_schedule'] == [list(row) for row in DEVELOPMENT]
    assert meta['protocol_sha256'] == hash_file(PROTOCOL)
    assert meta['collector_sha256'] == hash_file(HERE / 'collect_recovery_continuation.py')
    fixtures = out / 'fixtures' / 'manifest.json'
    anchors = load_manifest(fixtures)['anchors']
    log = out / 'episodes.jsonl'
    episodes = [json.loads(line) for line in log.read_text().splitlines()]
    assert read_json(out / 'collection-summary.json')['error'] is None
    rows, training = [], []
    for anchor, episode, setup in tqdm(zip(anchors, episodes, plan, strict=True), total=len(plan), desc='Replaying recovery traces'):
        for source in (anchor, episode):
            assert tuple(source[k] for k in ('seed', 'driver', 'planned_release_limit', 'idle_decisions')) == setup
        assert anchor['status'] == episode['status']
        if anchor['status'] == 'usable':
            label, counts = check_label_file(out, episode, anchor)
            if label is not None:
                training.append(label)
        else:
            assert episode['frozen'] is episode['flag'] is episode['teacher'] is None
            check_missing(anchor)
            counts = np.zeros(3, dtype=int)
        rows.append({**table_row(episode), 'eligible_labels': int(counts.sum()),
                     **{f'eligible_action_{i}': int(n) for i, n in enumerate(counts)}})
    support = {driver: [sum(row[f'eligible_action_{i}'] for row in rows if row['driver'] == driver)
                        for i in range(3)] for driver in ('scripted', 'uniform')}
    teacher_only = sum(row['paired_pickup_delta'] == 1 for row in rows)
    frozen_only = sum(row['paired_pickup_delta'] == -1 for row in rows)
    n_labels = sum(row['eligible_labels'] for row in rows)
    gate = (not smoke and len(rows) == len(plan) and teacher_only >= 4 and teacher_only > frozen_only
            and n_labels >= 128 and all(sum(counts) for counts in support.values())
            and all(map(sum, zip(*support.values()))))
    audit = dict(scheduled=len(plan), verified=len(rows), usable=sum(row['status'] == 'usable' for row in rows),
                 flagged=sum(row['flagged'] for row in rows), teacher_only=teacher_only, frozen_only=frozen_only,
                 successful_branches=len(training), eligible_labels=n_labels, eligible_by_driver_action=support,
                 replay_gate=gate, manifest_sha256=hash_file(fixtures), episodes_sha256=hash_file(log),
                 protocol_sha256=hash_file(PROTOCOL), verifier_sha256=hash_file(Path(__file__)), training=training)
    write_json(out / 'verified-recovery.json', audit)
    print(json.dumps({k: v for k, v in audit.items() if k != 'training'}, indent=2), flush=True)
    return audit, rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    verify(args.output, args.smoke)
