"""Replay two published opening-choice traces in ViZDoom and render a synchronized movie.

The predictions and controller buttons come from the frozen study. Replaying them
requires the bundled evidence and game environment, without the training archive.
"""

import argparse
from contextlib import chdir, ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile

from PIL import Image, ImageDraw
import vizdoom

from capture_panel import CaptureEngine, encoder, sha256
import render_atlas as a

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "TinyDoom-research/live_handoff/benchmark"))

PRE, HOLD, END = 105, 126, 315
ARMS = ("continue", "left", "right")
NAMES = {"continue": "Keep epoch 5", "left": "Open left", "right": "Open right"}
PICKS = {"direct": "direct selector", "auxiliary": "wall-trained selector"}
ACTIONS = {"0": "Forward", "1": "Turn left", "2": "Turn right"}
FPS = 35


def base_board(c, idx):
    im = Image.new("RGB", a.SIZE, a.BG)
    d = ImageDraw.Draw(im)
    a.tx(d, 56, 36, "TINYDOOM   /   OPENING CHOICES", 22, a.LEARNED, "m")
    a.tx(
        d,
        1864,
        39,
        f"SAVED HANDOFF  {c['seed']}   /   {idx} OF 2",
        21,
        a.QUIET,
        "m",
        "rt",
    )
    title = (
        "Can one early turn rescue a run?"
        if idx == 1
        else "Could the selector spoil a pickup?"
    )
    a.tx(d, 54, 83, title, 60, a.TEXT, "b")
    subtitle = (
        "The direct selector picks right. The wall-trained selector chooses to continue."
        if idx == 1
        else "This time both selectors choose left. The same three openings are available."
    )
    a.tx(d, 57, 171, subtitle, 32, a.TEXT)
    for i, arm in enumerate(ARMS):
        x = 56 + i * 612
        d.rectangle((x, 241, x + 583, 891), fill=a.SURFACE)
        a.tx(d, x + 18, 262, NAMES[arm], 35, a.TEXT, "b")
        picks = " and ".join(v for k, v in PICKS.items() if c["choices"][k] == arm)
        label = (
            "Picked by " + picks
            if picks
            else ("Baseline opening" if i == 0 else "Alternative opening")
        )
        a.tx(d, x + 20, 310, label, 21, a.LEARNED if picks else a.QUIET)
        d.line((x + 18, 786, x + 566, 786), fill=a.RULE, width=1)
    d.line((56, 918, 1864, 918), fill=a.RULE, width=2)
    a.tx(
        d,
        56,
        1008,
        "Each opening gets up to 96 decisions. Clocks measure game time from the same handoff.",
        23,
        a.QUIET,
    )
    return im


def scene(base, clips, c, tic, phase):
    im = base.copy()
    d = ImageDraw.Draw(im)
    for i, arm in enumerate(ARMS):
        r = c["runs"][arm]
        goal = r["goal_tic"]
        end = goal if goal is not None else r["end_tic"]
        x = 56 + i * 612
        t = min(tic, end)
        im.paste(clips[arm].get(t), (x, 348))
        a.tx(d, x + 564, 805, f"{t/FPS:.2f} s", 36, a.TEXT, "m", "rt")
        if tic >= end and goal is not None:
            label, tint = "Armor collected", a.OK
        elif tic >= end:
            label, tint = "Decision cap", a.STOP
        elif phase == "ready":
            label, tint = "Ready at handoff", a.QUIET
        else:
            label, tint = ACTIONS[r["buttons"][tic // 4]], a.TEXT
        a.tx(d, x + 18, 805, label, 29, tint, "b")
        holder = "Epoch 5" if arm == "continue" or tic >= 32 else "Fixed opening"
        if tic >= end:
            hint = f"{r['decisions']} controller decisions"
        elif phase == "ready":
            hint = "Playback begins together"
        else:
            hint = f"{holder}   /   decision {tic//4+1}"
        a.tx(d, x + 19, 857, hint, 19, a.QUIET, "m")
    if phase == "done":
        note = (
            "Only the right opening reached the armor. The direct selector rescued this run."
            if c["seed"] == 220017
            else "Continuing reached the armor. Both selectors gave up that pickup when they chose left."
        )
    elif phase == "ready" or tic < 32:
        note = "A left or right opening is two turns followed by six forward moves. Then epoch 5 takes over."
    else:
        note = "Epoch 5 is now choosing the buttons in every game. The early turns left it in different places."
    a.tx(d, 55, 951, note, 31, a.TEXT)
    return im


def last(report):
    im = Image.new("RGB", a.SIZE, a.BG)
    d = ImageDraw.Draw(im)
    co = report["cohort"]
    a.tx(d, 82, 67, "TINYDOOM   /   BOTH VALIDATION BLOCKS", 23, a.LEARNED, "m")
    a.tx(d, 78, 136, "How often did changing the opening help?", 57, a.TEXT, "b")
    a.tx(
        d,
        83,
        235,
        f"Each selector saw the same four images and chose once on each of {co['usable']:,} handoffs.",
        31,
        a.TEXT,
    )
    cols = [82, 907, 1234, 1545]
    for pos, label in zip(cols, ("CONTROLLER", "RESCUED", "SPOILED", "PICKUPS")):
        a.tx(d, pos, 369, label, 23, a.QUIET, "m")
    d.line((82, 417, 1835, 417), fill=a.RULE, width=2)
    for i, (k, name) in enumerate(
        (
            ("continue", "Always keep epoch 5"),
            ("direct", "Direct selector"),
            ("auxiliary", "Wall-trained selector"),
        )
    ):
        y = 464 + i * 122
        a.tx(d, cols[0], y, name, 38, a.TEXT, "b")
        baseline = k == "continue"
        for pos, val, col in [
            (
                cols[1],
                "—" if baseline else str(co[k]["gained"]),
                a.QUIET if baseline else a.OK,
            ),
            (
                cols[2],
                "—" if baseline else str(co[k]["lost"]),
                a.QUIET if baseline else a.STOP,
            ),
            (cols[3], str(co[k] if baseline else co[k]["pickups"]), a.TEXT),
        ]:
            a.tx(d, pos, y, val, 44, col, "m")
        d.line((82, y + 77, 1835, y + 77), fill=a.RULE, width=1)
    a.tx(
        d,
        82,
        888,
        "The direct selector rescued 39 pickups and spoiled 35. That left four extra pickups overall.",
        33,
        a.TEXT,
    )
    a.tx(
        d,
        82,
        977,
        "The two filmed handoffs are the first saved direct rescue and loss by seed in validation block B.",
        23,
        a.QUIET,
    )
    return im


def capture_arms(report, scratch):
    from environment import replay
    from record import record

    if report["vizdoom"] != vizdoom.__version__ or report["fps"] != FPS:
        raise ValueError("Unexpected ViZDoom version or replay clock")
    for case in report["starts"]:
        seed = case["seed"]
        fixture = record(
            scratch,
            seed,
            case["driver"],
            case["release_decisions"],
            case["idle_decisions"],
        )
        for arm in ARMS:
            run = case["runs"][arm]
            buttons = tuple(map(int, run["buttons"]))
            if (
                len(buttons) != run["decisions"]
                or sha256(bytes(buttons)) != run["actions_sha256"]
            ):
                raise ValueError(f"Corrupt buttons for seed {seed}, {arm}")
            with replay(fixture, scratch) as game, encoder(
                scratch / run["file"]
            ) as pipe:
                anchor = game.tic
                observed = CaptureEngine(game.game, pipe)
                if (
                    anchor != case["anchor_tic"]
                    or sha256(game.history().tobytes()) != case["anchor_sha256"]
                    or sha256(observed.last_rgb) != case["native_anchor_sha256"]
                ):
                    raise ValueError(f"Handoff mismatch on seed {seed}")
                game.game = observed
                for button in buttons:
                    if game.goal_tic is not None or game.end:
                        raise ValueError(
                            f"Recorded action after termination for {seed}, {arm}"
                        )
                    game.step(button)
                goal = None if game.goal_tic is None else game.goal_tic - anchor
                stop = "goal" if goal is not None else game.end
                if stop is None and len(buttons) == 96:
                    stop = "decision_cap"
                if (observed.frames, game.tic - anchor, goal, stop) != (
                    run["frames"],
                    run["end_tic"],
                    run["goal_tic"],
                    run["stop"],
                ):
                    raise ValueError(f"Game clock or pickup differs for {seed}, {arm}")


def render(report, scratch, output):
    encoded = scratch / "comparison.mp4"
    # The atlas decoder scales each native replay once in ffmpeg.
    with a.encode(encoded) as writer:
        try:
            with writer.stdin as stream:
                for idx, case in enumerate(report["starts"], 1):
                    board = base_board(case, idx)
                    with ExitStack() as resources:
                        clips = {}
                        for arm, run in case["runs"].items():
                            clip = a.Clip(scratch / run["file"], size=(584, 438))
                            resources.callback(clip.close)
                            clips[arm] = clip
                        a.still(stream, scene(board, clips, case, 0, "ready"), PRE)
                        deadline = max(run["end_tic"] for run in case["runs"].values())
                        for tic in range(deadline):
                            stream.write(
                                scene(board, clips, case, tic, "live").tobytes()
                            )
                        a.still(
                            stream, scene(board, clips, case, deadline, "done"), HOLD
                        )
                a.still(stream, last(report), END)
            if writer.wait():
                raise RuntimeError("Movie encoder failed")
        except BaseException:
            writer.kill()
            raise
    os.link(encoded, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="New MP4 file to create"
    )
    output = parser.parse_args().output.expanduser().resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = json.loads((HERE / "opening-evidence.json").read_text())
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp, chdir(tmp):
        scratch = Path(tmp)
        capture_arms(report, scratch)
        render(report, scratch, output)
    print(f"Verified six archived action traces and saved {output}")


if __name__ == "__main__":
    main()
