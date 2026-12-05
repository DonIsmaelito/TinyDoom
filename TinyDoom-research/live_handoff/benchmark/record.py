"""Create a NEW directory of development fixtures. Never overwrite frozen observations."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import vizdoom as vzd

from environment import BUTTONS, DELAY, IDLE, MixedPolicy, ReplayError, Round, digest, replay

# (engine and prefix RNG seed, driver, decisions before release, idle decisions).
# "first_block" releases on the first blocked forward action after four observations.
# Its decision limit remains recorded if a block is never observed.
PLAN = [
    (74001, "scripted", 8, 0), (74002, "uniform", 24, DELAY),
    (74003, "first_block", 160, 0), (74004, "uniform", 180, 0),
    (74005, "scripted", 320, DELAY), (74006, "uniform", 490, DELAY),
    (74101, "scripted", 520, 0), (74102, "scripted", 450, 0),
]


def scripted_step(game, policy):
    action = policy.next_action()
    reward = game.step(action)
    if not game.end and game.motion == "wall_blocked":
        policy.blocked()
    return action, reward


def record(directory, seed, driver, limit, idle):
    rng = np.random.default_rng(seed)
    script = MixedPolicy(rng)
    prefix = []
    row = dict(seed=seed, source="scripted", driver=driver, rng_seed=seed,
               planned_release_limit=limit, idle_decisions=idle, prefix=prefix)
    with Round(seed) as game:
        for _ in range(limit):
            if driver == "uniform":
                action = int(rng.integers(3))
                game.step(action)
            else:
                action, _ = scripted_step(game, script)
            prefix.append(BUTTONS[action])
            if game.end or (driver == "first_block" and game.index >= 4 and game.motion == "wall_blocked"):
                break
        row.update(release_index=game.index, release_motion=game.motion if not game.end else "terminal")
        status = "terminal_before_release" if game.end else "usable"
        for _ in range(idle):
            if game.end:
                break
            game.advance(IDLE)
            prefix.append(IDLE)
            if game.end:
                status = "terminal_during_delay"
        row.update(anchor=game.labels(), status=status)
        if status != "usable":
            return row
        frames = game.history()
        filename = f"rgb-{seed}.png"
        Image.fromarray(frames.reshape(256, 64, 3)).save(directory / filename)
        row.update(frames_file=filename, observation_sha256=digest(frames[-1].tobytes()))
    try:
        with replay(row, directory):
            pass
    except ReplayError as error:
        row.update(status="replay_mismatch", error=str(error))
    return row


def main(directory):
    directory.mkdir(parents=True, exist_ok=False)
    rows = [record(directory, *plan) for plan in PLAN]
    manifest = dict(schema=1, vizdoom=vzd.__version__, anchors=rows)
    raw = (json.dumps(manifest, separators=(",", ":")) + "\n").encode()
    (directory / "manifest.json").write_bytes(raw)
    (directory / "manifest.sha256").write_text(f"{digest(raw)}  manifest.json\n")
    for row in rows:
        print(row["seed"], row["status"], row["release_motion"], row["anchor"], row.get("error", ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
