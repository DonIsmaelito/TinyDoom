"""Offline development probes. Only the fixed sweep and MixedPolicy supply engine actions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from environment import FIXTURE, MixedPolicy, load_manifest, replay

HANDOFF = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HANDOFF))
from branch_policy.pixel_policy import callback, load_cpu
from shadow_mode import FROZEN_SHA

ACTIONS = ("forward", "turn_left", "turn_right")
CAP = 96
OFFSETS = (100000, 100001)
MANIFEST_SHA = "f552c14758c6a718a27d0aed32970ecb82bf86eb08f07c1beaed889ffcaa55d6"


def drive(row, offset, forced_first=None, observer=None):
    """Allocate the engine action before asking the observer for its suggestion."""
    driver = MixedPolicy(np.random.default_rng(row["seed"] + offset))
    suggestions = Counter()
    after_block = Counter()
    applied_actions = Counter()
    on_moving_forward = Counter()
    history_hashes = set()
    was_blocked = False
    agreements = 0
    raw_return = 0.0
    with replay(row, FIXTURE.parent) as game:
        start = game.tic
        for index in range(CAP):
            action = driver.next_action()
            if index == 0:
                natural_first = action
                if forced_first is not None:
                    action = forced_first
            if observer is not None:
                history = game.history()
                history_hashes.add(sha256(history.tobytes()).digest())
                suggestion = observer(history)
                applied_actions[ACTIONS[action]] += 1
                suggestions[ACTIONS[suggestion]] += 1
                agreements += suggestion == action
                if was_blocked:
                    after_block[ACTIONS[suggestion]] += 1
                if index == 0:
                    first_proposal = ACTIONS[suggestion]
            raw_return += game.step(action)
            if game.end:
                break
            if observer is not None and game.motion == "forward":
                on_moving_forward[ACTIONS[suggestion]] += 1
            was_blocked = game.motion == "wall_blocked"
            if was_blocked:
                driver.blocked()
        result = dict(natural_first=ACTIONS[natural_first], decisions=index + 1,
                      outcome=game.end or "decision_cap", goal=game.goal_tic is not None,
                      elapsed_tics=game.tic - start, raw_return=round(raw_return, 10),
                      tics_to_goal=None if game.goal_tic is None else game.goal_tic - start)
        if observer is not None:
            result.update(first_proposal=first_proposal, proposals=dict(suggestions),
                          applied_actions=dict(applied_actions), distinct_histories=len(history_hashes),
                          proposals_when_script_moved_forward=dict(on_moving_forward),
                          proposals_after_blocked_forward=dict(after_block), agreements=agreements)
        return result


def main(output):
    checkpoint = HANDOFF.parent / "results/live-policy-e185e43/selected.pt"
    if sha256(checkpoint.read_bytes()).hexdigest() != FROZEN_SHA:
        raise ValueError("Unexpected checkpoint")
    if sha256(FIXTURE.read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError("Unexpected development manifest")
    rows = load_manifest()["anchors"]
    observer = callback(load_cpu(checkpoint))
    baseline = json.loads((FIXTURE.parents[1] / "baselines.json").read_bytes())
    reference = {r["seed"]: r for r in baseline["policies"]["scripted_privileged"]}
    if baseline["manifest_sha256"] != MANIFEST_SHA or baseline["decision_cap"] != CAP:
        raise ValueError("Archived reference uses different fixtures or cap")
    results = []
    for row in rows:
        if row["status"] != "usable":
            continue
        passive = drive(row, OFFSETS[0], observer=observer)
        archived = reference[row["seed"]]
        for key in ("outcome", "goal", "decisions", "elapsed_tics", "tics_to_goal"):
            if passive[key] != archived[key]:
                raise ValueError(f"Archived baseline differs on {row['seed']}: {key}")
        if not np.isclose(passive["raw_return"], archived["raw_return"], rtol=0, atol=1e-9):
            raise ValueError("Archived baseline return differs")
        sweeps = {}
        for offset in OFFSETS:
            sweeps[str(offset)] = {name: drive(row, offset, forced_first=i) for i, name in enumerate(ACTIONS)}
        # This branch replayed exactly the same actions with inference switched off.
        matched = sweeps[str(OFFSETS[0])][passive["natural_first"]]
        if any(value != passive[key] for key, value in matched.items()):
            raise ValueError("Observer-on/off scripted results differ")
        results.append(dict(seed=row["seed"], start_remaining_tics=row["anchor"]["remaining_tics"],
                            start_rgb_sha256=row["observation_sha256"], scripted_shadow=passive,
                            first_action_sweep=sweeps))
    payload = dict(checkpoint_sha256=FROZEN_SHA, manifest_sha256=MANIFEST_SHA, decision_cap=CAP,
                   driver_rng_seed_offsets=OFFSETS, excluded={str(r["seed"]):r["status"]
                   for r in rows if r["status"] != "usable"}, anchors=results)
    with output.open("x") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
