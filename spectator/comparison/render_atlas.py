"""Render the synchronized full-panel replay from verified 35 Hz ViZDoom captures."""

import argparse
from pathlib import Path
from functools import lru_cache
from contextlib import ExitStack
import json
import shutil
import subprocess
import tempfile
from PIL import Image, ImageDraw, ImageFont

SEED = 412017
FPS = 35
SIZE = (1920, 1080)
PRE = 3 * FPS
HOLD = 3 * FPS
CARD = 10 * FPS
W, H = 312, 234

BG = "#101920"
SURFACE = "#19262F"
QUIET = "#95A8AC"
TEXT = "#F0F2E9"
RULE = "#384952"
LEARNED = "#76D3C2"
REFERENCE = "#EEB580"
OK = "#A6E18F"
STOP = "#F0A490"

NAMES = {
    "script": "Scripted explorer",
    "teacher": "Map-aware teacher",
    "epoch5": "Epoch 5 · CNN",
    "four-0": "Four-frame GRU",
    "four-1": "Four-frame GRU",
    "continuous-0": "Full-history GRU",
    "continuous-1": "Full-history GRU",
    "route-0": "Teacher-route GRU",
    "route-1": "Teacher-route GRU",
    "learner-0": "Learner-state GRU",
    "learner-1": "Learner-state GRU",
}
GRID = [
    "script",
    "teacher",
    "epoch5",
    None,
    "four-0",
    "four-1",
    "continuous-0",
    "continuous-1",
    "route-0",
    "route-1",
    "learner-0",
    "learner-1",
]
FONTS = {
    "r": "/System/Library/Fonts/Supplemental/Arial.ttf",
    "b": "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "m": "/System/Library/Fonts/Menlo.ttc",
}


@lru_cache(None)
def f(size, face="r"):
    path = FONTS[face]
    if not Path(path).is_file():
        path = {"r": "DejaVuSans.ttf", "b": "DejaVuSans-Bold.ttf", "m": "DejaVuSansMono.ttf"}[face]
    return ImageFont.truetype(path, size)


def tx(d, x, y, text, size, color=TEXT, face="r", anchor="lt"):
    d.text((x, y), text, font=f(size, face), fill=color, anchor=anchor)


def color(key):
    return REFERENCE if key in ("script", "teacher") else LEARNED


def full_name(key):
    return NAMES[key] + (f"  ·  run {key[-1]}" if "-" in key else "")


def position(slot):
    return 48 + 460 * (slot % 4), 137 + 291 * (slot // 4)


def grid_base():
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    tx(d, 48, 27, "TINYDOOM   /   MY WAY HOME", 21, LEARNED, "m")
    tx(d, 47, 56, "Eleven controllers, one handoff", 53, TEXT, "b")
    tx(d, 1872, 36, "MATCHED DEVELOPMENT REPLAY", 19, QUIET, "m", "rt")
    tx(d, 1872, 69, "Same starting position. Same time left to find the armor.", 25, TEXT, "r", "rt")
    for slot, key in enumerate(GRID):
        x, y = position(slot)
        d.rectangle((x, y, x + 442, y + 275), fill=SURFACE)
        if key is None:
            continue
        c = color(key)
        d.rectangle((x, y, x + 4, y + 30), fill=c)
        tx(d, x + 13, y + 5, NAMES[key], 25, TEXT, "b")
        if "-" in key:
            tx(d, x + 428, y + 8, "RUN " + key[-1], 16, c, "m", "rt")
        elif key in ("teacher", "script"):
            tx(d, x + 428, y + 8, "REFERENCE", 16, c, "m", "rt")
        else:
            tx(d, x + 428, y + 8, "LEARNED", 16, c, "m", "rt")
        tx(d, x + 324, y + 76, "ELAPSED", 15, QUIET, "m")
        tx(d, x + 324, y + 144, "seconds", 17, QUIET)
    d.line((48, 1007, 1872, 1007), fill=RULE, width=2)
    tx(
        d,
        48,
        1025,
        "The script senses blocked moves. The teacher knows the map. The nine learned players see game images.",
        23,
        TEXT,
    )
    tx(d, 1872, 1029, "RUN 0 / 1 = TRAINING SEED", 16, QUIET, "m", "rt")
    return im


class Clip:
    def __init__(self, path, size=(W, H)):
        self.size = size
        width, height = size
        self.frame_bytes = width * height * 3
        self.cmd = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-threads",
                "1",
                "-i",
                str(path),
                "-an",
                "-filter_threads",
                "1",
                "-vf",
                f"scale={width}:{height}:flags=lanczos",
                "-threads",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
        )
        self.index = -1
        self.frame = None

    def get(self, idx):
        while self.index < idx:
            data = self.cmd.stdout.read(self.frame_bytes)
            if len(data) != self.frame_bytes:
                raise ValueError(f"Missing frame {self.index+1} for {self.cmd.args}")
            self.frame = Image.frombytes("RGB", self.size, data)
            self.index += 1
        return self.frame

    def close(self):
        # A pickup can occur one frame before the engine closes the round.
        while self.cmd.stdout.read(65536):
            pass
        self.cmd.stdout.close()
        if self.cmd.wait():
            raise RuntimeError("Could not finish decoding the native replay")


def play_board(base, clips, runs, t, phase):
    im = base.copy()
    d = ImageDraw.Draw(im)
    reached = 0
    for slot, key in enumerate(GRID):
        if key is None:
            continue
        run = runs[key]
        goal = run["goal_tic"]
        end = goal if goal is not None else run["end_tic"]
        stopped = t >= end
        index = min(t, end, run["frames"] - 1)
        x, y = position(slot)
        im.paste(clips[key].get(index), (x, y + 36))
        stamp = min(t, end)
        tx(d, x + 322, y + 106, f"{stamp/FPS:.2f}", 30, TEXT, "m")
        if stopped and goal is not None:
            reached += 1
        status, tint = (
            ("PICKUP", OK)
            if stopped and goal is not None
            else ("TIME UP", STOP)
            if stopped
            else ("READY", QUIET)
            if phase == "held"
            else ("PLAYING", TEXT)
        )
        d.ellipse((x + 324, y + 208, x + 332, y + 216), fill=tint)
        tx(d, x + 339, y + 204, status, 16, tint, "m")
        if stopped:
            d.rectangle((x, y + 268, x + 311, y + 270), fill=tint)
    x, y = position(3)
    tx(d, x + 20, y + 22, "START 412017", 20, LEARNED, "m")
    desc = (
        "At the handoff" if phase == "held" else "Round complete" if phase == "done" else "After the handoff"
    )
    tx(d, x + 18, y + 53, desc, 32, TEXT, "b")
    tx(d, x + 20, y + 105, f"{t/FPS:.2f} s", 45, TEXT, "m")
    tx(d, x + 20, y + 167, f"{reached} / 11 have the armor", 23, TEXT)
    footer = "320 random actions, then 8 s idle" if phase == "held" else "Views freeze at pickup or timeout."
    tx(d, x + 20, y + 228, footer, 21, QUIET)
    return im


def results(runs, totals, native):
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    tx(d, 68, 42, "TINYDOOM   /   MATCHED DEVELOPMENT RUNS", 21, LEARNED, "m")
    best = min((r["goal_tic"], k) for k, r in runs.items() if r["goal_tic"] is not None)
    assert best[1] == "script"
    tx(d, 65, 85, "The script found the armor first on this start.", 56, TEXT, "b")
    tx(
        d,
        68,
        159,
        f"Across all {totals} starts, the script picked it up {native['script']} times. The map-aware teacher did it {native['teacher']} times.",
        31,
        TEXT,
    )
    tx(d, 68, 246, "CONTROLLER", 19, QUIET, "m")
    tx(d, 612, 246, "THIS HANDOFF", 19, QUIET, "m")
    tx(d, 950, 246, "ARMOR PICKUPS BY THE ROUND DEADLINE", 19, QUIET, "m")
    d.line((68, 282, 1852, 282), fill=RULE, width=1)
    keys = [k for k in GRID if k]
    for i, k in enumerate(keys):
        y = 301 + i * 62
        c = color(k)
        d.rectangle((69, y + 1, 74, y + 30), fill=c)
        tx(d, 94, y, full_name(k), 28, TEXT, "r")
        tic = runs[k]["goal_tic"]
        label = f"{tic/FPS:.2f} s" if tic is not None else "Time up"
        tx(d, 612, y + 2, label, 25, OK if tic is not None else STOP, "m")
        d.rectangle((950, y + 7, 1660, y + 23), fill=SURFACE)
        d.rectangle((950, y + 7, 950 + round(710 * native[k] / totals), y + 23), fill=c)
        tx(d, 1848, y + 1, f"{native[k]} / {totals}", 25, TEXT, "m", "rt")
    d.line((68, 990, 1852, 990), fill=RULE, width=1)
    tx(
        d,
        68,
        1012,
        "Run 0 and run 1 are independently trained checkpoints. Each controller replayed the same 95 usable handoffs.",
        24,
        QUIET,
    )
    return im


def encode(path):
    return subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x1080",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-an",
            "-threads",
            "3",
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "70",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def still(writer, im, count):
    data = im.tobytes()
    for _ in range(count):
        writer.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="Verified capture directory with manifest and clips")
    parser.add_argument("summary", type=Path, help="Published 95-start policy-panel.json")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.capture / "manifest.json").read_text())
    seed = manifest["seeds"][str(SEED)]
    runs = seed["runs"]
    if manifest["fps"] != FPS or set(runs) != set(NAMES):
        raise ValueError("The atlas needs all eleven native 35 Hz replays")
    total = seed["remaining_tics"]
    assert total == max(r["end_tic"] for r in runs.values())
    summary = json.loads(args.summary.read_text())
    base = grid_base()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work, ExitStack() as stack:
        path = Path(work) / "atlas.mp4"
        clips = {}
        for k, r in runs.items():
            path_in = args.capture / r["path"]
            clips[k] = Clip(path_in)
            stack.callback(clips[k].close)
        encoder = encode(path)
        with encoder.stdin as stream:
            still(stream, play_board(base, clips, runs, 0, "held"), PRE)
            for tic in range(total):
                stream.write(play_board(base, clips, runs, tic, "live").tobytes())
            still(stream, play_board(base, clips, runs, total, "done"), HOLD)
            still(stream, results(runs, summary["usable"], summary["methods"]["525"]), CARD)
        if encoder.wait():
            raise RuntimeError("ffmpeg failed to write the atlas")
        shutil.move(path, args.output)
    print(args.output, (PRE + total + HOLD + CARD) / FPS, "s", args.output.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
