"""Score a CPU pixel policy or the three reference policies on frozen development anchors."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from environment import FIXTURE, IDLE, MixedPolicy, load_manifest, replay

BASELINES = ("scripted_privileged", "uniform", "noop")


def score(row, directory, factory, cap, baseline=None):
    """factory() creates a fresh history -> action callback, with no evaluator metadata."""
    if cap < 1:
        raise ValueError("Decision cap must be positive")
    with replay(row, directory) as game:
        start = game.tic
        rng = np.random.default_rng(row["seed"] + 100000)
        script = MixedPolicy(rng)
        policy = factory() if baseline is None else None
        latencies = []
        raw_return = 0.0
        for _ in range(cap):
            pixels = game.history() if policy is not None else None
            then = perf_counter_ns()
            if baseline == "scripted_privileged":
                action = script.next_action()
            elif baseline == "uniform":
                action = int(rng.integers(3))
            elif baseline == "noop":
                action = None
            else:
                action = policy(pixels)
            latencies.append((perf_counter_ns() - then) / 1000)
            raw_return += game.advance(IDLE) if baseline == "noop" else game.step(action)
            if game.end:
                break
            if baseline == "scripted_privileged" and game.motion == "wall_blocked":
                script.blocked()
        return dict(anchor_id=row.get("id", str(row["seed"])), seed=row["seed"],
                    start_tic=start, start_rgb=row["observation_sha256"],
                    start_remaining_tics=row["anchor"]["remaining_tics"], decisions=len(latencies),
                    elapsed_tics=game.tic - start, outcome=game.end or "decision_cap",
                    goal=game.goal_tic is not None,
                    tics_to_goal=game.goal_tic - start if game.goal_tic is not None else None,
                    raw_return=raw_return,
                    decision_us_p50=round(float(np.median(latencies)), 3),
                    decision_us_p95=round(float(np.percentile(latencies, 95)), 3))


def evaluate(path, cap, policies):
    rows = load_manifest(path)["anchors"]
    usable = [row for row in rows if row["status"] == "usable"]
    results = {}
    for name, factory in policies.items():
        baseline = name if factory is None else None
        if baseline is not None and baseline not in BASELINES:
            raise ValueError("Unknown baseline " + name)
        results[name] = [score(row, path.parent, factory, cap, baseline) for row in usable]
    counts = Counter(row["status"] for row in rows)
    return dict(manifest_sha256=sha256(path.read_bytes()).hexdigest(), decision_cap=cap,
                fixture_counts={key: counts[key] for key in ("usable", "terminal_before_release",
                               "terminal_during_delay", "replay_mismatch")}, policies=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=FIXTURE)
    p.add_argument("--cap", type=int, default=96)
    p.add_argument("--policy", metavar="MODULE:FACTORY", help="Import a zero-argument CPU policy factory")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    policies = dict.fromkeys(BASELINES)
    if args.policy:
        module, factory = args.policy.split(":")
        policies = {args.policy: getattr(importlib.import_module(module), factory)}
    result = json.dumps(evaluate(args.manifest, args.cap, policies), indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end="")
