"""Observe kiosk frames and record aggregate timing; never send a game action."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import platform
import time

import numpy as np

from branch_policy.pixel_policy import callback, load_cpu

FROZEN_SHA = '2bf455d489aec52b164ca07ff04f2ab6737b6023bcadb8a5013cbb529724be62'


def make_observer(path):
    with path.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != FROZEN_SHA:
            raise ValueError('Shadow mode requires the frozen epoch-5 policy')
    return ShadowObserver(callback(load_cpu(path)))


def infer(policy, frames):
    started = time.perf_counter()
    action = policy(frames)
    if type(action) is not int or not 0 <= action < 3:
        raise ValueError('Invalid shadow proposal')
    return action, (time.perf_counter() - started) * 1000


class ShadowObserver:
    def __init__(self, policy, period=.25):
        self.policy = policy
        self.period = period
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.history = deque(maxlen=4)
        self.generation = None
        self.job = None
        self.last_submission = None
        self.last_tick = None
        self.owner = None
        self.counts = Counter()
        self.samples = {key: [] for key in ('callback', 'tick_gap', 'tick_work', 'human_reclaim')}
        self.started = time.perf_counter()

    def _poll(self, generation):
        if self.job is None or not self.job.done():
            return
        finished, self.job = self.job, None
        try:
            _, callback_ms = finished.result()
        except Exception:
            self.counts['proposal_errors'] += 1
        else:
            self.samples['callback'].append(callback_ms)
            self.counts['proposal_completed'] += 1
            if self.job_generation != generation:
                self.counts['proposal_stale'] += 1

    def observe(self, frame, generation, wall):
        if generation != self.generation:
            self.history.clear()
            self.generation = generation
        self._poll(generation)
        if frame is None:
            self.history.clear()
            return
        self.history.append(frame)
        if len(self.history) < 4 or (self.last_submission is not None and wall - self.last_submission < self.period):
            return
        if self.job is not None:
            self.counts['proposal_busy_skips'] += 1
            return
        self.job_generation = generation
        self.job = self.pool.submit(infer, self.policy, np.stack(self.history))
        self.counts['proposal_submitted'] += 1
        self.last_submission = wall

    def record_tick(self, now, owner, action, work, last_press, realtime):
        self.counts['ticks'] += 1
        self.counts['paused_ticks'] += owner == 'paused'
        self.samples['tick_work'].append(work * 1000)
        if self.last_tick is not None:
            self.samples['tick_gap'].append((now - self.last_tick) * 1000)
        if self.owner == 'scripted bot' and owner == 'human' and action is not None:
            self.counts['human_reclaims'] += 1
            if realtime and last_press is not None:
                self.samples['human_reclaim'].append((now - last_press) * 1000)
        if owner == 'scripted bot' and self.owner != owner:
            self.counts['scripted_takeovers'] += 1
        self.last_tick, self.owner = now, owner

    def close(self, mode):
        self.pool.shutdown(wait=True, cancel_futures=False)
        self._poll(self.generation)
        timing = {name: dict(samples=len(values), p50_ms=float(np.median(values)),
                             p95_ms=float(np.percentile(values, 95)), max_ms=float(max(values)))
                  for name, values in self.samples.items() if values}
        return dict(mode=mode, platform=platform.machine(), system=platform.system(),
                    checkpoint_sha256=FROZEN_SHA, wall_seconds=time.perf_counter() - self.started,
                    counts=dict(self.counts), timing=timing)


def shadow_tick(engine, now, observer, read_frame, *, realtime=True):
    started = time.perf_counter()
    frame = read_frame(engine.game) if engine.controls.focused else None
    generation = (engine.completed, engine.controls.focus_epoch)
    observer.observe(frame, generation, started)
    owner, action, display = engine.tick(now)
    observer.record_tick(now, owner, action, time.perf_counter() - started, engine.controls.last_press, realtime)
    return owner, action, display
