"""Replay a partially played My Way Home round, then step it without auto-reset."""
from collections import deque
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import vizdoom as vzd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from collect import BLOCKED_DISTANCE, MixedPolicy, make_game, read_frame, read_pose

BUTTONS = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
IDLE = (0, 0, 0)
TICS = 4
DELAY = 70  # 8 seconds at 35 Hz, four tics per decision
FIXTURE = HERE / "fixtures" / "manifest.json"


class ReplayError(ValueError):
    pass


def digest(data):
    return sha256(data).hexdigest()


def action_buttons(action):
    if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)) or not 0 <= action < 3:
        raise ValueError("Policy must return an integer action in [0, 2]")
    return BUTTONS[action]


def load_manifest(path=FIXTURE):
    path = Path(path)
    raw = path.read_bytes()
    if digest(raw) != path.with_suffix(".sha256").read_text().split()[0]:
        raise ReplayError("Manifest SHA-256 mismatch")
    manifest = json.loads(raw)
    if manifest["schema"] != 1 or manifest["vizdoom"] != vzd.__version__:
        raise ReplayError("Unsupported schema or ViZDoom version")
    return manifest


class Round:
    """One synchronous CPU engine. Its initial round matches the kiosk's first round."""
    def __init__(self, seed):
        self.game = make_game(seed)
        self.frames = deque([read_frame(self.game)], maxlen=4)
        self.index = 0
        self.end = None
        self.motion = "spawn"
        self.start_tic = self.game.get_episode_time()
        self.tics_played = 0
        self.goal_tic = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.game.close()

    @property
    def tic(self):
        return self.start_tic + self.tics_played

    @property
    def remaining(self):
        return self.game.get_episode_timeout() - (self.tic - self.start_tic)

    def history(self):
        if self.end or len(self.frames) != 4:
            raise ValueError("A live four-frame history is required")
        return np.stack(self.frames)

    def step(self, action):
        """Advance a deployable action and return its unmodified engine reward."""
        return self.advance(action_buttons(action))

    def advance(self, vector):
        buttons = tuple(vector)
        if self.end or buttons not in (*BUTTONS, IDLE) or any(type(v) is not int for v in buttons):
            raise ValueError("Invalid button vector or finished episode")
        before = read_pose(self.game)[:2] if buttons == BUTTONS[0] else None
        # Count real advances: the map clock returns to zero on a successful exit.
        # Hold the same three buttons for the entire decision, as the kiosk does.
        self.game.set_action(list(buttons))
        reward = 0.0
        for _ in range(TICS):
            self.game.advance_action(1)
            reward += self.game.get_last_reward()
            self.tics_played += 1
            if self.goal_tic is None and self.game.get_game_variable(vzd.GameVariable.ARMOR) > 0:
                self.goal_tic = self.tic
            if self.game.is_episode_finished():
                break
        self.index += 1
        if self.game.is_episode_finished():
            # The bundled WAD awards +1 on armor pickup and exits. Living reward is negative.
            if self.goal_tic is not None:
                self.end = "goal"
            elif self.game.is_episode_timeout_reached():
                self.end = "engine_timeout"
            else:
                self.end = "other_terminal"
        else:
            self.frames.append(read_frame(self.game))
            if before is not None:
                distance = math.dist(before, read_pose(self.game)[:2])
                self.motion = "wall_blocked" if distance < BLOCKED_DISTANCE else "forward"
            elif buttons == IDLE:
                self.motion = "idle"
            else:
                self.motion = "turn_left" if buttons == BUTTONS[1] else "turn_right"
        return reward

    def labels(self):
        return dict(decision_index=self.index, episode_tic=self.tic,
                    remaining_tics=self.remaining, outcome=self.end or "live")


def replay(row, fixture_dir):
    """Return an owned, open Round at the verified anchor. Use as a context manager."""
    if row["status"] != "usable":
        raise ReplayError("Anchor excluded: " + row["status"])
    game = Round(row["seed"])
    try:
        release = row["release_index"]
        if not 0 < release <= len(row["prefix"]) or len(row["prefix"]) - release != row["idle_decisions"]:
            raise ReplayError("Invalid prefix length or release index")
        for index, vector in enumerate(row["prefix"], 1):
            if index > release and tuple(vector) != IDLE:
                raise ReplayError("Nonempty input during idle delay")
            game.advance(vector)
            if game.end:
                raise ReplayError(f"Terminal during replay at decision {index}: {game.end}")
            if index == release and game.motion != row["release_motion"]:
                raise ReplayError("Release motion mismatch")
        if game.goal_tic is not None:
            raise ReplayError("Goal already collected before handoff")
        if game.labels() != row["anchor"]:
            raise ReplayError("Anchor timing or outcome mismatch")
        frames = game.history()
        with Image.open(Path(fixture_dir) / row["frames_file"]) as image:
            if image.mode != "RGB" or image.size != (64, 256):
                raise ReplayError("Expected four vertically stacked RGB frames")
            expected = np.asarray(image).reshape(4, 64, 64, 3)
        for offset, (observed, reference) in enumerate(zip(frames, expected)):
            if not np.array_equal(observed, reference):
                raise ReplayError(f"RGB mismatch at seed {row['seed']}, decision {game.index - 3 + offset}")
        if digest(frames[-1].tobytes()) != row["observation_sha256"]:
            raise ReplayError("Anchor RGB checksum mismatch")
        return game
    except BaseException:
        game.game.close()
        raise
