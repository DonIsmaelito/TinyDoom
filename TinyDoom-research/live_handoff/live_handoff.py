"""Local ViZDoom kiosk with human priority and an optional TinyDoom preview."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from hashlib import sha256
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from collect import MixedPolicy, make_game, read_frame, read_pose

CHECKPOINT_SHA = 'ba0eebccd49f0bc31b1dc95761449e68ea673aaddda880dd8355fa9ee671a8ed'
TICS = 4
ACTION_LABELS = ('forward', 'left', 'right')
KEYS = {'w': 0, 'up': 0, 'a': 1, 'left': 1, 'd': 2, 'right': 2}


@dataclass
class Handoff:
    last_input: float
    idle_seconds: float = 8.0
    pressed: dict = field(default_factory=dict)
    pending: int | None = None
    armed: bool = False
    focused: bool = True
    focus_epoch: int = 0
    last_press: float | None = None

    def press(self, key, now):
        if key in KEYS:
            if key not in self.pressed:
                self.pending = KEYS[key]
                self.last_press = now
            self.pressed[key] = KEYS[key]
            self.last_input = now

    def release(self, key, now):
        if key in self.pressed:
            del self.pressed[key]
            self.last_input = now

    def focus(self, active, now):
        self.focused = active
        self.focus_epoch += 1
        self.pressed.clear()
        self.pending = None
        self.last_press = None
        self.last_input = now

    def choose(self, now):
        if not self.focused:
            return 'paused', None
        if self.pending is not None:
            action, self.pending = self.pending, None
            return 'human', action
        if self.pressed:
            return 'human', next(reversed(self.pressed.values()))
        if self.armed and now - self.last_input >= self.idle_seconds:
            return 'scripted bot', None
        return 'human', None


class Engine:
    def __init__(self, seed, now, idle_seconds):
        self.game = make_game(seed)
        self.bot = MixedPolicy(np.random.default_rng(seed))
        self.controls = Handoff(now, idle_seconds)
        self.owner = None
        self.completed = 0
        self.total_reward = 0.0

    def tick(self, now):
        owner, action = self.controls.choose(now)
        if owner != self.owner:
            self.bot.reset()
            self.owner = owner
        if owner == 'paused':
            return owner, None, None
        if owner == 'scripted bot':
            action = self.bot.next_action()
        before = read_pose(self.game)[:2] if owner == 'scripted bot' and action == 0 else None
        frame = read_frame(self.game) if action is not None else None
        self.total_reward += self.game.make_action([action == i for i in range(3)], TICS)
        if self.game.is_episode_finished():
            self.game.new_episode()
            self.bot.reset()
            self.completed += 1
        elif before is not None and math.dist(before, read_pose(self.game)[:2]) < 1:
            self.bot.blocked()
        return owner, action, frame

    def close(self):
        self.game.close()


def load_predictor(path):
    import torch

    from model import build_model

    if sha256(path.read_bytes()).hexdigest() != CHECKPOINT_SHA:
        raise ValueError('Checkpoint does not match the verified TinyDoom demo weights')
    torch.set_num_threads(1)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = build_model('cnn')
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model.eval()


def predict(model, frame, action):
    import torch

    with torch.inference_mode():
        image = torch.from_numpy(np.array(frame, copy=True)).permute(2, 0, 1)[None].float() / 255
        predicted, _ = model(image, torch.tensor([action], dtype=torch.long))
        if not torch.isfinite(predicted).all():
            raise FloatingPointError('Nonfinite live prediction')
        return (predicted[0].permute(1, 2, 0).clamp(0, 1) * 255).round().byte().numpy()


def kiosk(seed, idle, seconds, checkpoint, shadow_log=None):
    import tkinter as tk
    from PIL import ImageTk

    try:
        window = tk.Tk()
    except tk.TclError as error:
        raise SystemExit(
            f'Cannot open the desktop game window: {error}. '
            'Run this command on a graphical desktop, or add --smoke to test CPU inference headlessly.'
        ) from None
    observer = None
    if shadow_log is not None:
        from shadow_mode import make_observer, shadow_tick

        if shadow_log.exists() or shadow_log.is_symlink() or not shadow_log.parent.is_dir():
            raise SystemExit('Choose a new shadow log path in an existing directory.')
        observer = make_observer(ROOT / 'TinyDoom-research/results/live-policy-e185e43/selected.pt')
    model = load_predictor(checkpoint) if checkpoint else None
    started = time.monotonic()
    engine = Engine(seed, started, idle)
    pool = ThreadPoolExecutor(max_workers=1) if model is not None else None
    window.title('TinyDoom | live My Way Home handoff')
    live, preview = tk.Label(window), tk.Label(window)
    live.grid(row=0, column=0, padx=8, pady=8)
    preview.grid(row=0, column=1, padx=8, pady=8)
    status = tk.StringVar()
    caption = tk.StringVar(value='Sampled next-frame prediction' if pool else 'Prediction preview off')
    tk.Label(window, textvariable=status, font=('TkDefaultFont', 15)).grid(row=1, column=0, columnspan=2)
    tk.Label(window, textvariable=caption).grid(row=2, column=1)
    tk.Label(window, text='W/A/D or arrows | Escape: stop | Click here before playing').grid(row=2, column=0)
    armed = tk.BooleanVar()

    def arm():
        engine.controls.armed = armed.get()
        engine.controls.last_input = time.monotonic()
        window.focus_set()

    tk.Checkbutton(window, text='Enable scripted idle driver', variable=armed, command=arm).grid(row=3, column=0)
    window.bind('<KeyPress>', lambda event: engine.controls.press(event.keysym.lower(), time.monotonic()))
    window.bind('<KeyRelease>', lambda event: engine.controls.release(event.keysym.lower(), time.monotonic()))
    window.bind('<FocusOut>', lambda event: engine.controls.focus(False, time.monotonic()) if event.widget == window else None)
    window.bind('<FocusIn>', lambda event: engine.controls.focus(True, time.monotonic()) if event.widget == window else None)
    window.bind('<Escape>', lambda _: window.destroy())
    live.bind('<Button-1>', lambda _: window.focus_set())
    window.focus_set()
    job = None
    job_action = None
    last_preview = 0.0
    deadline = started + seconds
    next_tick = started

    def paint(label, frame, size):
        label.image = ImageTk.PhotoImage(Image.fromarray(frame).resize(size, Image.Resampling.NEAREST))
        label.configure(image=label.image)

    def update():
        nonlocal job, job_action, last_preview, next_tick
        now = time.monotonic()
        if now >= deadline:
            window.destroy()
            return
        step = shadow_tick(engine, now, observer, read_frame) if observer else engine.tick(now)
        owner, action, frame = step
        paint(live, engine.game.get_state().screen_buffer, (640, 480))
        suffix = ' | SHADOW: OBSERVE ONLY' if observer else ''
        status.set(f'LIVE ENGINE: {owner.upper()} | {math.ceil(deadline - now)} s left | rounds ended: {engine.completed}{suffix}')
        if job is not None and job.done():
            try:
                paint(preview, job.result(), (256, 256))
                caption.set(f'Sampled model forecast ({job_action})')
            except Exception:
                caption.set('Prediction unavailable; live control unaffected')
            job = None
        if pool and job is None and frame is not None and now - last_preview >= .35:
            job_action = ACTION_LABELS[action]
            job = pool.submit(predict, model, frame, action)
            last_preview = now
        next_tick = max(next_tick + TICS / 35, now)
        window.after(max(1, round(1000 * (next_tick - time.monotonic()))), update)

    try:
        update()
        window.mainloop()
    finally:
        engine.close()
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
        if observer:
            with shadow_log.open('x') as stream:
                json.dump(observer.close('desktop_kiosk'), stream, indent=2)
                stream.write('\n')


def smoke(checkpoint):
    started = time.perf_counter()
    model = load_predictor(checkpoint) if checkpoint else None
    engine = Engine(2718, 0, .5)
    engine.controls.armed = True
    ticks, takeovers, reclaims, predictions = 0, 0, 0, 0
    try:
        for block in range(30):
            now = block * 2.0
            engine.controls.press('w', now)
            owner, action, frame = engine.tick(now)
            assert (owner, action) == ('human', 0)
            if model is not None and block % 5 == 0:
                assert predict(model, frame, action).shape == (64, 64, 3)
                predictions += 1
            assert engine.tick(now + .6)[:2] == ('human', 0), 'A held key must not trigger takeover'
            engine.controls.release('w', now + .65)
            assert engine.tick(now + 1)[:2] == ('human', None)
            assert engine.tick(now + 1.2)[0] == 'scripted bot'
            takeovers += 1
            engine.controls.press('a', now + 1.21)
            engine.controls.release('a', now + 1.22)
            assert engine.tick(now + 1.23)[:2] == ('human', 1), 'Human taps must preempt the next bot action'
            reclaims += 1
            ticks += 5
            engine.controls.focus(False, now + 1.3)
            assert engine.tick(now + 1.4)[:2] == ('paused', None)
            engine.controls.focus(True, now + 1.5)
        row = dict(population='local_headless_vizdoom_virtual_clock', engine_ticks=ticks, idle_takeovers=takeovers,
                   human_reclaims=reclaims, checkpoint_forwards=predictions, focus_pauses=takeovers,
                   wall_seconds=time.perf_counter() - started)
    finally:
        engine.close()
    print(row, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--idle', type=float, default=8)
    parser.add_argument('--minutes', type=float, default=60)
    parser.add_argument('--seed', type=int, default=2718)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--checkpoint', type=Path, help='Enable preview with the verified TinyDoom checkpoint')
    parser.add_argument('--shadow-log', type=Path, help='Save aggregate observer-only timings')
    args = parser.parse_args()
    if args.idle <= 0 or args.minutes <= 0:
        parser.error('Idle and session duration must be positive')
    if args.smoke:
        if args.shadow_log:
            parser.error('Use rehearse_shadow.py for a headless shadow test')
        smoke(args.checkpoint)
    else:
        kiosk(args.seed, args.idle, args.minutes * 60, args.checkpoint, args.shadow_log)
