"""Capture verified, tic-by-tic footage from the archived 95-handoff controller panel."""
import argparse
from contextlib import chdir, contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch
import vizdoom

HERE = Path(__file__).resolve().parent
RESEARCH_CODE = HERE.parents[1] / "TinyDoom-research"
FPS = 35
WIDTH, HEIGHT = 320, 240


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class CaptureEngine:
    """Observe each native tic inside Round.advance without changing its action or timing."""

    def __init__(self, engine, pipe, skip=0):
        self.engine = engine
        self.pipe = pipe
        self.frames = 0
        self.skip = skip
        self.tic = 0
        self.track = []
        self.held_terminal_frames = 0
        self.last_rgb = None
        self.write_state()

    def __getattr__(self, key):
        return getattr(self.engine, key)

    def write_state(self):
        if self.tic < self.skip:
            return
        state = self.engine.get_state()
        if state is None:
            if self.last_rgb is None or not self.engine.is_episode_finished():
                raise RuntimeError("No engine frame is available")
            self.held_terminal_frames += 1
        else:
            x = self.engine.get_game_variable(vizdoom.GameVariable.POSITION_X)
            y = self.engine.get_game_variable(vizdoom.GameVariable.POSITION_Y)
            self.track.append([self.tic - self.skip, round(x, 4), round(y, 4)])
            screen = state.screen_buffer
            if screen.shape != (HEIGHT, WIDTH, 3) or screen.dtype != np.uint8:
                raise ValueError(f"Unexpected screen format {screen.shape}, {screen.dtype}")
            self.last_rgb = screen.tobytes()
        self.pipe.write(self.last_rgb)
        self.frames += 1

    def advance_action(self, tics):
        if tics != 1:
            raise ValueError("Capture expects the benchmark's single-tic engine advances")
        result = self.engine.advance_action(tics)
        self.tic += tics
        self.write_state()
        return result


@contextmanager
def encoder(output):
    pending = output.with_suffix(".partial.mp4")
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
        "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-threads", "2", "-crf", "16", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(pending),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        try:
            yield process.stdin
            process.stdin.close()
            if process.wait():
                raise RuntimeError(f"ffmpeg encoding failed for {output}")
            pending.replace(output)
        except BaseException:
            process.kill()
            process.wait()
            pending.unlink(missing_ok=True)
            raise


def policy(panel, name, seed, prefix):
    if name == "script":
        scripted = panel.MixedPolicy(np.random.default_rng(seed + 100000))
        return lambda game: scripted.next_action(), scripted
    if name == "teacher":
        navigator = panel.Navigator(panel.MAZE)
        return lambda game: navigator.choose(panel.read_pose(game.game)), None
    if name == "epoch5":
        return lambda game: panel.EPOCH5(game.history()), None
    continuous = name.startswith("continuous-")
    stream = panel.RGBStream(panel.MODELS[name], "continuous" if continuous else "four")
    if continuous:
        _, stream.hidden = stream.model(prefix[:-1].unsqueeze(0))
    else:
        for frame in prefix[-4:-1]:
            stream.observe(frame)
    return lambda game: int(stream.observe(torch.from_numpy(game.frames[-1].copy())).argmax()), None


def capture_lane(panel, row, fixtures, prefix, controller, reference, destination, out):
    choose, script = policy(panel, controller, row["seed"], prefix)
    with panel.replay(row, fixtures) as game:
        anchor_tic = game.tic
        with encoder(destination) as pipe:
            observed = CaptureEngine(game.game, pipe)
            anchor_rgb_sha = sha256(observed.last_rgb)
            game.game = observed
            actions = []
            pickup = None
            while not game.end:
                action = int(choose(game))
                game.step(action)
                actions.append(action)
                if script and not game.end and game.motion == "wall_blocked":
                    script.blocked()
                if game.goal_tic is not None and pickup is None:
                    pickup = len(actions)
                if len(actions) > 525:
                    raise ValueError("Exceeded native decision cap")
            end_tic = game.tic - anchor_tic
            result = {
                "trace_sha256": sha256(bytes(actions)),
                "decisions": len(actions),
                "pickup_decision": pickup,
                "stop": game.end,
                "goal_tic": None if game.goal_tic is None else game.goal_tic - anchor_tic,
                "end_tic": end_tic,
            }
            if result != reference:
                raise ValueError(f"Trace mismatch at {row['seed']} / {controller}: {result} != {reference}")
            if observed.frames != end_tic + 1:
                raise ValueError("Engine and frame clocks disagree")
    return {
        **result,
        "path": destination.relative_to(out).as_posix(),
        "frames": observed.frames,
        "held_terminal_frames": observed.held_terminal_frames,
        "anchor_native_rgb_sha256": anchor_rgb_sha,
        "actions": actions,
        "track": observed.track,
    }


def capture_prefix(row, destination, out, expected_hash):
    from environment import Round
    release = row["release_index"] * 4
    first = max(0, release - 70)
    with Round(row["seed"]) as game, encoder(destination) as pipe:
        observed = CaptureEngine(game.game, pipe, skip=first)
        game.game = observed
        for buttons in row["prefix"]:
            game.advance(buttons)
        if sha256(observed.last_rgb) != expected_hash:
            raise ValueError("Lead-in final native RGB differs from recorded handoff")
        if game.labels() != row["anchor"]:
            raise ValueError("Lead-in timing differs from handoff")
        return {"path": destination.relative_to(out).as_posix(), "frames": observed.frames,
                "release_tic": release - first, "handoff_tic": observed.frames - 1,
                "anchor_native_rgb_sha256": expected_hash}


def checkpoint_hashes(research):
    # initialize() verifies the actual weights against these manifests before capturing.
    result = {}
    for name in ("memory", "supervision"):
        base = research / f"TinyDoom-research/results/live-policy-{name}-paired-v1"
        for checkpoint in json.loads((base / "final-checkpoints.json").read_text())["checkpoints"]:
            result[f"{checkpoint['arm']}-{checkpoint['seed']}"] = checkpoint["sha256"]
    return result


def capture_handoff(panel, out, fixtures, seed, reference):
    cell = panel.CELLS[(seed - 412000) % len(panel.CELLS)]
    row = panel.record(fixtures, seed, *cell)
    if row["status"] != "usable":
        raise ValueError(f"Unexpected handoff status at {seed}: {row['status']}")
    with Image.open(fixtures / row["frames_file"]) as image:
        if image.mode != "RGB" or image.size != (64, 256):
            raise ValueError(f"Malformed four-frame observation at {seed}")
        stack_hash = sha256(image.tobytes())
    anchor = {
        "driver": row["driver"],
        "release_decisions": row["release_index"],
        "idle_decisions": row["idle_decisions"],
        "remaining_tics": row["anchor"]["remaining_tics"],
        "anchor_tic": row["anchor"]["episode_tic"],
        "anchor_sha256": row["observation_sha256"],
        "anchor_stack_sha256": stack_hash,
    }
    if any(reference[key] != value for key, value in anchor.items()):
        raise ValueError(f"Archived four-frame observation or handoff timing mismatch at {seed}")
    prefix = panel.prefix_rgb(row, fixtures)
    folder = out / str(seed)
    folder.mkdir()
    entry = {**anchor, "runs": {}}
    for name, expected in reference["runs"].items():
        run = capture_lane(panel, row, fixtures, prefix, name, expected, folder / f"{name}.mp4", out)
        if run["anchor_native_rgb_sha256"] != reference["anchor_native_rgb_sha256"]:
            raise ValueError(f"Native handoff screen differs at {seed} / {name}")
        entry["runs"][name] = run
        print(f"{seed} {name}: verified {run['frames']} frames, {run['stop']}", flush=True)
    if reference["include_prefix"]:
        entry["prefix"] = capture_prefix(row, folder / "prefix.mp4", out, reference["anchor_native_rgb_sha256"])
    return entry


@torch.inference_mode()
def capture(research, destination):
    research = research.resolve()
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new capture directory: {destination}")
    evidence = json.loads((HERE / "panel-evidence.json").read_text())
    # Load the frozen policies from the archived snapshot. The local adapter supports offline imports.
    sys.path[:0] = [
        str(RESEARCH_CODE / "action_outcome"),
        str(RESEARCH_CODE / "standalone"),
        str(research / "TinyDoom-research/live_handoff/branch_policy"),
    ]
    os.environ.setdefault("ALSOFT_DRIVERS", "null")
    import controller_panel as panel

    original = panel.provenance(list(map(int, evidence["seeds"])))
    if (original["revision"] != evidence["benchmark_commit"]
            or original["vizdoom"] != evidence["vizdoom"]
            or original["sha256"] != evidence["source_sha256"]):
        raise ValueError("Benchmark source, scenario or engine version differs from the cited evidence")
    if panel.hash_file(Path(panel.__file__)) != evidence["controller_panel_sha256"]:
        raise ValueError("Controller panel implementation differs from the original run")
    weights = {"epoch5": panel.hash_file(panel.CHECKPOINT), **checkpoint_hashes(research)}
    if weights != evidence["checkpoint_sha256"]:
        raise ValueError("The checkpoint manifests differ from the original run")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".panel-capture-") as temporary:
        scratch = Path(temporary)
        out = scratch / "captures"
        out.mkdir()
        fixtures = scratch / "fixtures"
        fixtures.mkdir()
        manifest = {
            "fps": FPS, "width": WIDTH, "height": HEIGHT, "tics_per_decision": 4,
            "python": sys.version.split()[0], "vizdoom": vizdoom.__version__, "torch": str(torch.__version__),
            "benchmark_commit": original["revision"], "source_sha256": original["sha256"],
            "checkpoint_sha256": weights, "controller_panel_sha256": evidence["controller_panel_sha256"],
            "archived_rows_sha256": evidence["archived_rows_sha256"],
            "action_ids": ["forward", "left", "right"],
            "frame_clock": "Frame zero is the handoff. Frame n is n/35 game seconds later. A terminal tic without a screen buffer holds the last observed engine frame.",
            "seeds": {},
        }
        # initialize switches directories and checks all eight paired model files while loading them.
        with chdir(scratch):
            panel.initialize(scratch)
            for value, reference in evidence["seeds"].items():
                manifest["seeds"][value] = capture_handoff(panel, out, fixtures, int(value), reference)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        out.rename(destination)
    print(f"Verified capture manifest: {destination / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", type=Path, required=True, help="Prepared research snapshot containing TinyDoom-live-benchmark")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the verified lane videos and manifest")
    args = parser.parse_args()
    capture(args.research, args.output)
