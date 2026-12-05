"""Accelerated real-engine rehearsal; excludes wall-clock GUI and operator behavior."""
import time

from tqdm import tqdm

from live_handoff import Engine, TICS


def main():
    start = time.perf_counter()
    nominal_seconds = 3600
    control_hz = 35 / TICS
    engine = Engine(2718, 0, 8.0)
    engine.controls.armed = True
    transitions = {'human_steps': 0, 'scripted_steps': 0, 'visitor_preemptions': 0}
    previous = 'human'
    try:
        for tick in tqdm(range(round(nominal_seconds * control_hz)), desc='Rehearsal control ticks'):
            now = tick / control_hz
            # A new visitor takes the controls every ~60 seconds, holding a key for ~2 seconds.
            stage = tick % round(60 * control_hz)
            if stage == 0:
                engine.controls.press('w', now)
            elif stage == round(2 * control_hz):
                engine.controls.release('w', now)
            owner, action, _ = engine.tick(now)
            if owner == 'human':
                transitions['human_steps'] += action is not None
            else:
                transitions['scripted_steps'] += action is not None
            if stage == 0:
                assert (owner, action) == ('human', 0)
                transitions['visitor_preemptions'] += previous == 'scripted bot'
            previous = owner
        assert transitions['visitor_preemptions'] == 59 and engine.completed > 0
        row = dict(population='local_headless_engine_virtual_clock', nominal_seconds=nominal_seconds,
                   engine_ticks=tick + 1, episodes_ended=engine.completed,
                   wall_seconds=time.perf_counter()-start, **transitions)
    finally:
        engine.close()
    print(row, flush=True)


if __name__ == '__main__':
    main()
