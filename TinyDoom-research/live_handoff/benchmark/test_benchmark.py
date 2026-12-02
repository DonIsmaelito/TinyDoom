from collections import deque
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
import math

import numpy as np
from PIL import Image
import pytest
import vizdoom as vzd

from environment import BUTTONS, DELAY, FIXTURE, IDLE, MixedPolicy, ReplayError, action_buttons, load_manifest, replay
from collect import make_game, read_pose
from evaluate_policy import BASELINES, score
from record import PLAN, record


@pytest.fixture(scope="module")
def rows():
    return {row["seed"]: row for row in load_manifest()["anchors"]}


def test_actions_and_observations_match_kiosk(rows):
    row = rows[74002]
    with closing(make_game(row["seed"])) as kiosk:
        assert kiosk.get_available_buttons() == [vzd.Button.MOVE_FORWARD, vzd.Button.TURN_LEFT, vzd.Button.TURN_RIGHT]
        assert [action_buttons(i) for i in range(3)] == [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
        assert kiosk.get_ticrate() == 35
        tail = deque(maxlen=4)
        for vector in row["prefix"]:
            kiosk.make_action(vector, 4)
            pixels = Image.fromarray(kiosk.get_state().screen_buffer)
            assert pixels.size == (320, 240)
            tail.append(np.asarray(pixels.resize((64, 64), Image.Resampling.BOX)))
        with replay(row, FIXTURE.parent) as game:
            np.testing.assert_array_equal(game.history(), np.stack(tail))
            assert game.tic == kiosk.get_episode_time()
            assert game.game.get_total_reward() == pytest.approx(kiosk.get_total_reward())
    assert row["prefix"][-DELAY:] == [list(IDLE)] * 70


@pytest.mark.parametrize("bad", [-1, 3, True, None, 0.5])
def test_policy_action_domain(bad):
    with pytest.raises(ValueError):
        action_buttons(bad)


def test_every_frozen_candidate_reproduces(rows, tmp_path):
    assert len(rows) == len(PLAN)
    for plan in PLAN:
        row = rows[plan[0]]
        # JSON normalizes generated tuple vectors to lists on disk.
        produced = json.loads(json.dumps(record(tmp_path, *plan)))
        assert produced == row
        if row["status"] == "usable":
            with replay(row, FIXTURE.parent) as game:
                assert game.tic > game.start_tic
                assert game.index == len(row["prefix"])
        else:
            assert row["seed"] == 74006 and row["status"] == "terminal_during_delay"
            assert row["anchor"]["outcome"] == "engine_timeout"
            assert len(row["prefix"]) - row["release_index"] == 35
            with pytest.raises(ReplayError):
                replay(row, FIXTURE.parent)


def test_equal_starts_and_pixel_only_callback(rows):
    seen = []
    def factory():
        def callback(history):
            assert history.shape == (4, 64, 64, 3) and history.dtype == np.uint8
            seen.append(sha256(history[-1].tobytes()).hexdigest())
            history[:] = 0  # callback owns its copy
            return np.int64(0)
        return callback

    row = rows[74001]
    results = [score(row, FIXTURE.parent, factory, 1)]
    results.extend(score(row, FIXTURE.parent, None, 1, b) for b in BASELINES)
    for result in results:
        assert (result["start_tic"], result["start_remaining_tics"]) == (42, 2068)
        assert result["start_rgb"] == seen[0] == row["observation_sha256"]
        assert result["elapsed_tics"] == 4 and not result["goal"]
        assert result["outcome"] == "decision_cap"
        assert result["raw_return"] == pytest.approx(-0.0004)


def test_goal_timeout_and_cap(rows):
    # Independent kiosk trace: a +1 pickup on decision seven, exit on decision eight.
    row = rows[74102]
    with closing(make_game(74102)) as kiosk:
        for vector in row["prefix"]:
            kiosk.make_action(vector, 4)
        bot = MixedPolicy(np.random.default_rng(174102))
        rewards = []
        while not kiosk.is_episode_finished():
            action = bot.next_action()
            before = read_pose(kiosk)[:2]
            rewards.append(kiosk.make_action(BUTTONS[action], 4))
            if not kiosk.is_episode_finished() and action == 0 and math.dist(before, read_pose(kiosk)[:2]) < 1:
                bot.blocked()
            assert len(rewards) <= 8
        assert kiosk.get_game_variable(vzd.GameVariable.ARMOR) == 100
        assert rewards[-2:] == pytest.approx([0.9996, -0.0001])
    goal = score(row, FIXTURE.parent, None, 96, "scripted_privileged")
    assert goal["outcome"] == "goal" and goal["goal"]
    assert (goal["tics_to_goal"], goal["elapsed_tics"]) == (28, 29)
    assert goal["raw_return"] == pytest.approx(sum(rewards))
    capped = score(row, FIXTURE.parent, None, 7, "scripted_privileged")
    assert capped["goal"] and capped["outcome"] == "decision_cap"
    timeout = score(rows[74101], FIXTURE.parent, None, 5, "noop")
    assert timeout["outcome"] == "engine_timeout" and not timeout["goal"]
    assert timeout["elapsed_tics"] == 20 and timeout["tics_to_goal"] is None
    assert timeout["raw_return"] == pytest.approx(-0.002)


def test_manifest_and_prefix_tampering(rows, tmp_path):
    path = tmp_path / "manifest.json"
    path.write_bytes(FIXTURE.read_bytes() + b" ")
    path.with_suffix(".sha256").write_bytes(FIXTURE.with_suffix(".sha256").read_bytes())
    with pytest.raises(ReplayError, match="SHA-256"):
        load_manifest(path)
    row = deepcopy(rows[74001])
    row["prefix"][0] = list(IDLE) if row["prefix"][0] != list(IDLE) else list(BUTTONS[0])
    with pytest.raises(ReplayError):
        replay(row, FIXTURE.parent)
    row = deepcopy(rows[74101])
    row["anchor"]["remaining_tics"] += 4
    with pytest.raises(ReplayError, match="timing"):
        replay(row, FIXTURE.parent)
    row = rows[74001]
    with Image.open(FIXTURE.parent / row["frames_file"]) as image:
        pixels = np.array(image)
    pixels[0, 0, 0] ^= 1  # corrupt oldest history frame, leave anchor hash intact
    Image.fromarray(pixels).save(tmp_path / row["frames_file"])
    with pytest.raises(ReplayError, match="RGB"):
        replay(row, tmp_path)
