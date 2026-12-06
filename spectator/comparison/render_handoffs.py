"""Edit two verified, matched ViZDoom replays into a silent 1080p comparison."""

import argparse
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

FPS, WIDTH, HEIGHT = 35, 1920, 1080
BG, PANEL, RULE = "#111719", "#1D2628", "#3A494B"
WHITE, SUB, MUTED = "#F7F3E9", "#C5CFCD", "#A3B6B4"
GOLD, MINT, BLUE, PEACH = "#EDC66D", "#91DDC2", "#9DCAE8", "#F0AE91"
GOOD, EXPIRED = "#A8EDB1", "#FFAD95"
LANES = {
    "epoch5": ("Epoch 5", "PIXEL POLICY", GOLD),
    "learner-0": ("Learner-0", "PIXEL POLICY", MINT),
    "script": ("Explorer", "SCRIPTED BASELINE", PEACH),
    "teacher": ("Map teacher", "MAP + POSITION", BLUE),
}
POSITIONS = [(48, 142), (970, 142), (48, 567), (970, 567)]
SEEDS = ("412007", "412012")


@lru_cache(maxsize=None)
def font(size, kind="body"):
    mac = Path("/System/Library/Fonts")
    family = "Menlo.ttc" if kind == "number" else "HelveticaNeue.ttc"
    index = 1 if kind == "bold" else 0
    if (mac / family).exists():
        return ImageFont.truetype(str(mac / family), size, index=index)
    family = {"number": "DejaVuSansMono.ttf", "bold": "DejaVuSans-Bold.ttf"}.get(kind, "DejaVuSans.ttf")
    return ImageFont.truetype(family, size)


def write(draw, xy, s, size, fill=WHITE, kind="body", anchor="lt"):
    draw.text(xy, str(s), font=font(size, kind), fill=fill, anchor=anchor)


def box(draw, xy, color):
    draw.rectangle(xy, fill=color)


def new_canvas():
    img = Image.new("RGB", (WIDTH, HEIGHT), BG)
    return img, ImageDraw.Draw(img)


def header(draw, title, right):
    write(draw, (50, 24), "TINYDOOM   /   MY WAY HOME", 20, MINT, "bold")
    write(draw, (48, 56), title, 54, kind="bold")
    write(draw, (1870, 73), right, 25, SUB, "number", "rt")
    draw.line((48, 126, 1872, 126), fill=RULE, width=2)


def secs(tics):
    return f"{tics / FPS:.2f} s"


def event(run):
    return run["end_tic"] if run["goal_tic"] is None else run["goal_tic"]


@contextmanager
def decoded(path, max_frames):
    # Count from the first frame. Seeking on keyframes can hide a one-tic error.
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "1",
        "-i",
        str(path),
        "-frames:v",
        str(max_frames),
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:

        def read():
            data = proc.stdout.read(320 * 240 * 3)
            if len(data) != 320 * 240 * 3:
                raise ValueError(f"Short RGB stream from {path}")
            return Image.frombytes("RGB", (320, 240), data)

        try:
            yield read
        finally:
            proc.stdout.close()
            if proc.wait():
                raise RuntimeError(f"Decoding failed for {path}")


@contextmanager
def encoded(path):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-vf",
        "scale=out_color_matrix=bt709",
        "-video_track_timescale",
        "35000",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            yield lambda frame: proc.stdin.write(frame.tobytes())
        finally:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f"Encoding failed for {path}")


def first_frame(folder, seed):
    with decoded(folder / seed["runs"]["epoch5"]["path"], 1) as read:
        return read()


def opening(root, dest):
    base, d = new_canvas()
    header(d, "Who finds the armor?", "01  /  THE HANDOFF")
    write(d, (1045, 217), "One hallway, four players", 55, kind="bold")
    write(d, (1047, 323), "A script walks through the maze,", 36, SUB)
    write(d, (1047, 375), "then releases the controls.", 36, SUB)
    write(d, (1047, 474), "After eight seconds of idle time,", 36, SUB)
    write(d, (1047, 526), "four controllers get a turn from", 36, SUB)
    write(d, (1047, 578), "that exact spot. Watch for the armor.", 36, SUB)
    d.line((1048, 683, 1835, 683), fill=RULE, width=2)
    write(
        d, (48, 981), "Development seed 412007    /    Actual ViZDoom footage    /    Game speed 1×", 27, SUB
    )
    with decoded(root / SEEDS[0] / "prefix.mp4", 350) as read, encoded(dest) as send:
        for i in range(350):
            im = base.copy()
            im.paste(read().resize((948, 711), Image.Resampling.NEAREST), (48, 192))
            draw = ImageDraw.Draw(im)
            idle = max(0, i - 70)
            label = "Script is walking" if i < 70 else "Controls released"
            write(draw, (1047, 727), label, 30, MINT, "bold")
            if i >= 70:
                write(draw, (1047, 785), f"{idle / FPS:.1f} / 8.0 s idle", 43, kind="number")
                box(draw, (1050, 875, 1790, 882), RULE)
                box(draw, (1050, 875, 1050 + round(740 * idle / 280), 882), MINT)
            send(im)
    return 350


def trail_projection(seed):
    # One north-up scale per start preserves real relative distances across all four views.
    tracks = [seed["runs"][k]["track"] for k in LANES]
    xs = [p[1] for track in tracks for p in track]
    ys = [p[2] for track in tracks for p in track]
    mid_x, mid_y = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    scale = min(280 / max(1, max(xs) - min(xs)), 89 / max(1, max(ys) - min(ys)))
    return [
        [(int(p[0]), round((p[1] - mid_x) * scale), round((mid_y - p[2]) * scale)) for p in track]
        for track in tracks
    ]


def board_base(seed, number):
    im, d = new_canvas()
    label = "Four controllers take over" if number == 1 else "A different starting point"
    header(d, label, f"HANDOFF 0{number}  /  SEED {SEEDS[number-1]}")
    for (x, y), (name, role, color) in zip(POSITIONS, LANES.values()):
        box(d, (x, y, x + 900, y + 405), PANEL)
        box(d, (x, y, x + 4, y + 405), color)
        write(d, (x + 553, y + 27), role, 20, color, "bold")
        write(d, (x + 552, y + 63), name, 42, kind="bold")
        write(d, (x + 553, y + 239), "PATH SINCE HANDOFF", 17, MUTED, "bold")
        d.line((x + 554, y + 268, x + 865, y + 268), fill=RULE, width=1)
    return im


def note(number, tic, active, seed):
    if not active:
        if number == 1:
            return "All four found the armor."
        turns = len(seed["runs"]["epoch5"]["actions"])
        return f"Epoch 5 turned {turns} times without taking a step. The explorer covered ground and also ran out of time."
    if tic < 95:
        if number == 1:
            return (
                "The two learned players see four RGB frames. The teacher can read the map and its position."
            )
        return "A seeded random walk set up this handoff. All four start in the same spot with 52.69 seconds left."
    if number == 1:
        if tic >= 384:
            return "The explorer is still looking. The round allows it to keep playing past the 96-decision checkpoint."
        if active == 1:
            return "Three clocks have stopped. Follow the explorer’s trail while it searches for the armor."
        return "Each clock stops on the first game tick when that player collects the armor."
    if tic < 384:
        return "Watch the upper-left view. Epoch 5 keeps turning, and its trail stays at the starting dot."
    if tic < 630:
        return "Decision 96 has passed. Learner-0 and the teacher have the armor. The explorer is still searching."
    decisions = tic // 4
    if tic < 1300:
        return f"Epoch 5 has made {decisions} turns and zero forward moves. The same doorway keeps coming back into view."
    forward = seed["runs"]["script"]["actions"][:decisions].count(0)
    return f"The explorer has tried {forward} forward moves. Epoch 5 is still on its starting spot with {(seed['remaining_tics']-tic)/FPS:.1f} seconds left."


def board(root, seed, number, dest):
    base = board_base(seed, number)
    projected = trail_projection(seed)
    runs = [seed["runs"][name] for name in LANES]
    ends = [event(run) for run in runs]
    # Include the event frame and hold the result for two seconds.
    count = max(ends) + 1 + 2 * FPS
    with ExitStack() as stack:
        send = stack.enter_context(encoded(dest))
        reads = [stack.enter_context(decoded(root / run["path"], end + 1)) for run, end in zip(runs, ends)]
        images = [None] * len(runs)
        trails = [[] for run in runs]
        cursors = [0] * len(runs)
        for tic in range(count):
            im = base.copy()
            d = ImageDraw.Draw(im)
            active = 0
            for j, ((x, y), (_, _, color), run, end) in enumerate(zip(POSITIONS, LANES.values(), runs, ends)):
                cutoff = min(tic, end)
                if tic <= end:
                    images[j] = reads[j]().resize((512, 384), Image.Resampling.NEAREST)
                im.paste(images[j], (x + 17, y + 11))
                finished = tic >= end
                if finished:
                    found = run["goal_tic"] is not None
                    status, ink = ("ARMOR FOUND", GOOD) if found else ("TIME EXPIRED", EXPIRED)
                else:
                    active += 1
                    action = run["actions"][tic // 4]
                    status = ("MOVE FORWARD", "TURN LEFT", "TURN RIGHT")[action]
                    ink = SUB
                write(d, (x + 551, y + 121), secs(cutoff), 51, kind="number")
                write(d, (x + 554, y + 193), status, 23, ink, "bold")
                points = projected[j]
                while cursors[j] < len(points) and points[cursors[j]][0] <= cutoff:
                    _, px, py = points[cursors[j]]
                    position = (x + 706 + px, y + 325 + py)
                    if not trails[j] or position != trails[j][-1]:
                        trails[j].append(position)
                    cursors[j] += 1
                trail = trails[j]
                if len(trail) > 1:
                    d.line(trail, fill=color, width=3)
                if trail:
                    sx, sy = trail[0]
                    ex, ey = trail[-1]
                    d.ellipse((sx - 6, sy - 6, sx + 6, sy + 6), outline=WHITE, width=2)
                    d.ellipse((ex - 4, ey - 4, ex + 4, ey + 4), fill=color)
            write(d, (50, 1005), note(number, tic, active, seed), 28, SUB)
            write(d, (1868, 1008), "1× GAME TIME", 21, MINT, "bold", "rt")
            send(im)
    return count


def next_start(root, seed, path):
    im, d = new_canvas()
    header(d, "What changes at the next handoff?", "02  /  A NEW START")
    im.paste(first_frame(root, seed).resize((896, 672), Image.Resampling.NEAREST), (50, 205))
    write(d, (1020, 311), "Seed 412012", 58, kind="bold")
    write(d, (1022, 422), "This time a random walk sets up", 36, SUB)
    write(d, (1022, 474), "the handoff. Control passes straight", 36, SUB)
    write(d, (1022, 526), "to each player, with no idle delay.", 36, SUB)
    d.line((1022, 643, 1820, 643), fill=RULE, width=2)
    write(d, (1022, 697), f'{secs(seed["remaining_tics"])} left in the round', 40, MINT, "bold")
    count = 4 * FPS
    with encoded(path) as send:
        for _ in range(count):
            send(im)
    return count


def results(summary, path):
    n = summary["usable"]
    im, d = new_canvas()
    header(d, f"Who finished across {n} handoffs?", "03  /  THE FULL PANEL")
    write(
        d,
        (52, 189),
        "Same starts. Same round deadlines. Count one win for a player that picks up the armor.",
        36,
        SUB,
    )
    x0, x1 = 485, 1490
    for factor in (0, 0.25, 0.5, 0.75, 1):
        x = x0 + round((x1 - x0) * factor)
        d.line((x, 305, x, 795), fill=RULE, width=1)
    write(d, (x0, 266), "0", 23, MUTED, "number")
    write(d, (x1, 266), str(n), 23, MUTED, "number", "rt")
    for j, (k, (name, _, color)) in enumerate(LANES.items()):
        y = 375 + j * 117
        wins = summary["methods"]["525"][k]
        write(d, (54, y - 13), name, 42, kind="bold")
        box(d, (x0, y, x1, y + 23), PANEL)
        box(d, (x0, y, x0 + round((x1 - x0) * wins / n), y + 23), color)
        write(d, (1800, y - 13), f"{wins} / {n}", 43, color, "number", "rt")
    write(
        d,
        (54, 875),
        "The map teacher had the most wins. Of these two pixel policies, Learner-0 reached the armor more often.",
        31,
        SUB,
    )
    write(
        d,
        (54, 941),
        "The two filmed starts were selected to show how the paths differ. The counts include every usable start.",
        27,
        MUTED,
    )
    count = 9 * FPS
    with encoded(path) as send:
        for _ in range(count):
            send(im)
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "capture",
        type=Path,
        help="Directory containing the verified capture manifest, prefix and lane videos",
    )
    p.add_argument("summary", type=Path, help="Matched 95-start policy-panel.json aggregate")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    manifest = json.loads((args.capture / "manifest.json").read_text())
    if manifest["fps"] != FPS or (manifest["width"], manifest["height"]) != (320, 240):
        raise ValueError("Unexpected native frame clock or dimensions")
    seeds = [manifest["seeds"][s] for s in SEEDS]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as scratch:
        temp = Path(scratch)
        scenes = [
            ("Before the handoff", lambda f: opening(args.capture, f)),
            ("Four players from seed 412007", lambda f: board(args.capture, seeds[0], 1, f)),
            ("A new starting point", lambda f: next_start(args.capture, seeds[1], f)),
            ("Four players from seed 412012", lambda f: board(args.capture, seeds[1], 2, f)),
            ("Pickups across 95 starts", lambda f: results(json.loads(args.summary.read_text()), f)),
        ]
        ticks = 0
        chapter = [";FFMETADATA1", "title=TinyDoom | Who finds the armor?"]
        files = []
        for i, (title, render) in enumerate(scenes):
            path = temp / f"scene{i}.mp4"
            count = render(path)
            print(f"{title}: {count} frames", flush=True)
            chapter.extend(
                ["[CHAPTER]", f"TIMEBASE=1/{FPS}", f"START={ticks}", f"END={ticks+count}", f"title={title}"]
            )
            files.append(f"file '{path.name}'")
            ticks += count
        (temp / "cuts.txt").write_text("\n".join(files) + "\n")
        (temp / "chapters.txt").write_text("\n".join(chapter) + "\n")
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "1",
                "-i",
                str(temp / "cuts.txt"),
                "-i",
                str(temp / "chapters.txt"),
                "-map",
                "0:v:0",
                "-map_metadata",
                "1",
                "-map_chapters",
                "1",
                "-c",
                "copy",
                # MP4 segment durations are rounded to milliseconds. Snap back to 35 Hz at each cut.
                "-bsf:v",
                "setts=pts=round(PTS/1000)*1000:dts=round(DTS/1000)*1000:duration=1000",
                "-video_track_timescale",
                "35000",
                "-movflags",
                "+faststart",
                str(temp / "final.mp4"),
            ],
            check=True,
        )
        (temp / "final.mp4").replace(args.output)


if __name__ == "__main__":
    main()
