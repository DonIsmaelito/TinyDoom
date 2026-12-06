"""Render two replayed action sequences with the three published Doom image predictors.

Usage: python spectator/comparison/render_forecasts.py --output forecasts.mp4
Requires the project Python dependencies, including ONNX Runtime, and ffmpeg on PATH.
"""
import argparse
from contextlib import chdir
from functools import cache
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SEED = 610051
FPS = 12
WIDTH, HEIGHT = 1440, 810
BACKGROUND = "#10181a"
PAPER = "#f3eee3"
SECONDARY = "#c0c8c3"
MUTED = "#a3b1ae"
RULE = "#3d5052"
ENGINE = "#9ce6bc"
LEFT = "#f9b077"
RIGHT = "#95c9e2"
PANELS = (
    ("ViZDoom", "Actual 64 × 64 game view"),
    ("Original CNN", "Learns one step at a time"),
    ("ConvGRU", "Starts with four real views"),
    ("Four-step CNN", "Trained on a four-step loss"),
)


def collect_forecasts():
    """Use the experiment's collection, preprocessing and inference code on one new seed."""
    sys.path[:0] = [str(ROOT), str(ROOT / "TinyDoom-research/miniworld_transfer")]
    import torch
    from collect import make_game
    from doom_forecasts import FINAL_HASH, FUTURES, collect
    from history_benchmark import load_model, predict
    from model import ActionConditionedUNet, rollout

    game = make_game(SEED - 1)
    try:
        recording = collect(game, SEED)
        repeat = collect(game, SEED)
        if recording is None or not recording[-1].all():
            raise ValueError("Illustration ended before all ten decisions")
        if repeat is None or not all(
            np.array_equal(a, b) for a, b in zip(recording, repeat, strict=True)
        ):
            raise ValueError("Engine frames differed across repeated recordings")
    finally:
        game.close()

    history, past, truth, _ = recording
    torch.set_num_threads(1)
    forecasts = []
    for name in ("cnn", "convgru"):
        session = load_model(ROOT / f"demo/models/{name}.onnx", name)
        forecasts.append(predict(session, history, past, FUTURES, name))

    weights = ROOT / "TinyDoom-research/results/training/cnn-k4-30ep-seed0-cont-v1/weights-only.pt"
    if sha256(weights.read_bytes()).hexdigest() != FINAL_HASH:
        raise ValueError("Unexpected four-step CNN checkpoint")
    model = ActionConditionedUNet().eval()
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    anchor = history[-1]
    context = torch.from_numpy(np.repeat(anchor[None, None], len(FUTURES), axis=0))
    with torch.inference_mode():
        forecasts.append(rollout(model, context, torch.from_numpy(FUTURES)).clamp(0, 1).numpy())
    return anchor, [truth, *forecasts], FUTURES


@cache
def font(size, face):
    candidates = {
        "sans": ("SFNS.ttf", "DejaVuSans.ttf", "Arial.ttf"),
        "bold": ("Arial Bold.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf"),
        "mono": ("SFNSMono.ttf", "DejaVuSansMono.ttf", "consola.ttf"),
    }
    for candidate in candidates[face]:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def text(draw, position, content, size, color=PAPER, face="sans", anchor="la"):
    draw.text(position, content, font=font(size, face), fill=color, anchor=anchor)


def draw_frame(branch, step, anchor, streams, actions):
    left = branch == 1
    accent = LEFT if left else RIGHT
    frame = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(frame)
    text(draw, (46, 31), "TINYDOOM", 19, ENGINE, "bold")
    text(draw, (161, 31), " /  WORLD MODEL FORECASTS", 17, SECONDARY, "mono")
    text(draw, (1392, 31), f"SEED {SEED}   /   BRANCH {branch} OF 2", 17, SECONDARY, "mono", "ra")
    title = "Two left turns, then eight steps forward" if left else "Same hallway, two right turns this time"
    text(draw, (44, 70), title, 47, face="bold")
    text(draw, (46, 136),
         "The engine executes each move. The three predictors draw what they expect to see.", 25, SECONDARY)

    for index, ((name, detail), images) in enumerate(zip(PANELS, streams, strict=True)):
        x = 46 + index * 343
        color = SECONDARY if index else ENGINE
        draw.line((x, 201, x + 319, 201), fill=RULE if index else ENGINE, width=3)
        text(draw, (x, 213), name, 26, face="bold")
        text(draw, (x, 249), detail, 18, SECONDARY)
        rgb = images[branch, step - 1] if step else anchor
        pixels = (rgb.transpose(1, 2, 0).clip(0, 1) * 255).round().astype(np.uint8)
        frame.paste(Image.fromarray(pixels).resize((320, 320), Image.Resampling.NEAREST), (x, 282))
        draw.rectangle((x, 282, x + 319, 601), outline=RULE)
        if index == 0:
            label = f"GAME TIME   {step * 4 / 35:>4.2f} s"
        elif step == 0:
            label = "STARTING PICTURE"
        else:
            error = np.abs(rgb - streams[0][branch, step - 1]).mean()
            label = f"PIXEL ERROR  {error:.3f}"
        text(draw, (x, 617), label, 16, color, "mono")

    draw.line((46, 657, 1394, 657), fill=RULE)
    text(draw, (46, 678), f"STEP {step:02} / {len(actions)}", 21, PAPER, "mono")
    for number, action in enumerate(actions, 1):
        x = 254 + (number - 1) * 52
        fill = accent if number == step else BACKGROUND
        draw.rounded_rectangle((x, 677, x + 45, 711), 4, fill=fill,
                               outline=accent if number <= step else RULE)
        text(draw, (x + 22, 682), ("F", "L", "R")[action], 18,
             BACKGROUND if number == step else SECONDARY, "mono", "ma")
    text(draw, (1392, 682), "L / R  TURN     F  FORWARD", 17, SECONDARY, "mono", "ra")
    if step == 0:
        note = "All panels start on the last real picture. From here, each model feeds its own drawing back in."
    elif step < 6:
        note = "Watch the doorway and the wall edges as the camera turns. The buttons are identical across all four views."
    elif left:
        note = "The engine reveals the lights ahead. By step ten the models have lost most of the hallway detail."
    else:
        note = "The engine comes up against brick. The forecasts still carry patches of blue from the starting doorway."
    text(draw, (46, 740), note, 23)
    text(draw, (46, 782),
         "ILLUSTRATIVE REPLAY   •   SLOWED FOR VIEWING   •   PIXEL ERROR = MEAN ABSOLUTE RGB DIFFERENCE ON A 0–1 SCALE",
         14, MUTED, "mono")
    return frame


def render_branch(branch, anchor, streams, actions):
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
        "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
        "-i", "-", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
        "-crf", "17", "-pix_fmt", "yuv420p", f"branch-{branch}.mp4",
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin:
            for step in range(len(actions) + 1):
                frame = draw_frame(branch, step, anchor, streams, actions).tobytes()
                holds = 30 if step in (0, len(actions)) else 10
                for _ in range(holds):
                    encoder.stdin.write(frame)
        if encoder.wait():
            raise RuntimeError(f"ffmpeg failed to encode branch {branch}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New MP4 path")
    output = parser.parse_args().output.expanduser().resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    if not shutil.which("ffmpeg"):
        parser.error("Install ffmpeg with the libx264 encoder")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch, chdir(scratch):
        anchor, streams, actions = collect_forecasts()
        for branch in (1, 2):
            render_branch(branch, anchor, streams, actions[branch])
        Path("clips.txt").write_text("file 'branch-1.mp4'\nfile 'branch-2.mp4'\n")
        subprocess.run([
            "ffmpeg", "-nostdin", "-loglevel", "error", "-n", "-f", "concat",
            "-i", "clips.txt", "-c", "copy", "-movflags", "+faststart", "-metadata",
            "title=TinyDoom | World model forecasts", "complete.mp4",
        ], check=True)
        # A completed movie becomes visible atomically, even with competing invocations.
        os.link("complete.mp4", output)


if __name__ == "__main__":
    main()
