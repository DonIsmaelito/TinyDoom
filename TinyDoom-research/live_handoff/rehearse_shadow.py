"""Headless real-engine rehearsal with synthetic operator inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

from tqdm import tqdm

from live_handoff import Engine, ROOT, TICS, read_frame
from shadow_mode import make_observer, shadow_tick

PERIOD = TICS / 35
CHECKPOINT = ROOT / 'TinyDoom-research/results/live-policy-e185e43/selected.pt'


def operator(engine, tick, now):
    phase = tick % 105
    if phase == 0:
        engine.controls.press('w' if tick % 210 == 0 else 'a', now)
    elif phase == 18:
        engine.controls.release('w', now)
        engine.controls.release('a', now)
    elif phase in (20, 23):
        engine.controls.focus(phase == 23, now)


def run(ticks, observer=None, paced=False):
    engine = Engine(2718, 0, 8)
    engine.controls.armed = True
    digest = sha256()
    started = time.monotonic()
    due = started
    try:
        for tick in tqdm(range(ticks), desc='Paced ticks' if paced else 'Matched event trace', leave=False):
            if paced:
                time.sleep(max(0, due - time.monotonic()))
            now = time.monotonic() - started if paced else tick * PERIOD
            operator(engine, tick, now)
            step = shadow_tick(engine, now, observer, read_frame, realtime=False) if observer else engine.tick(now)
            owner, action, _ = step
            if not paced:
                digest.update(repr((owner, action, engine.completed, engine.total_reward)).encode())
                digest.update(bytes(engine.game.get_state().screen_buffer))
            if tick % 105 == 0:
                assert owner == 'human' and action == (0 if tick % 210 == 0 else 1)
            if tick % 105 in (20, 21, 22):
                assert owner == 'paused' and action is None
            due += PERIOD
        return digest.hexdigest(), engine.completed
    finally:
        engine.close()


def main(output, seconds):
    paired_ticks = 360
    baseline, rounds = run(paired_ticks)
    observer = make_observer(CHECKPOINT)
    observer.period = 0
    observed, observed_rounds = run(paired_ticks, observer)
    pair_stats = observer.close('headless_paired_virtual_clock')
    assert baseline == observed and rounds == observed_rounds, 'Shadowing changed actual actions, rewards or frames'
    assert pair_stats['counts'].get('proposal_completed', 0) > 0
    assert pair_stats['counts'].get('proposal_errors', 0) == 0
    observer = make_observer(CHECKPOINT)
    run(round(seconds / PERIOD), observer, paced=True)
    timed = observer.close('headless_real_time_synthetic_input')
    counts = timed['counts']
    assert counts['proposal_submitted'] == counts['proposal_completed'] and counts.get('proposal_errors', 0) == 0
    payload = dict(matched_ticks=paired_ticks, matched_trace_sha256=baseline, matched_trace=True,
                   paired=pair_stats, paced=timed, requested_paced_seconds=seconds,
                   timing_scope='No GUI, display, real keyboard, network, or visitor data')
    with output.open('x') as stream:
        json.dump(payload, stream, indent=2)
        stream.write('\n')
    assert json.loads(output.read_text())['matched_trace']
    print(json.dumps(payload), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seconds', type=float, default=60)
    args = parser.parse_args()
    if not 15 <= args.seconds <= 3600 or args.output.exists():
        parser.error('Use a new output path and 15–3600 paced seconds')
    main(args.output, args.seconds)
