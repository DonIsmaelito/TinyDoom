"""Preregister and score a one-shot forward override on fresh synthetic handoffs."""
import argparse
import asyncio
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic, perf_counter_ns

import numpy as np
import qualia
import torch
from tqdm import tqdm
import vizdoom as vzd

from pixel_policy import callback, load_cpu
from probe_stall_recovery import CAP, CHECKPOINT, HERE, ROOT, provenance
from environment import load_manifest, replay
from record import record

PREVIOUS = ROOT / 'TinyDoom-research/results/live-policy-recovery-continuation-v1'
AUDIT = PREVIOUS.with_name('live-policy-divergence-audit-v1') / 'summary.json'
PROTOCOL = HERE / 'one_shot_override_protocol.md'
MODELS = {'epoch5': CHECKPOINT, 'recovery': PREVIOUS / 'recovery-step256.pt'}
HASHES = {'epoch5': '2bf455d489aec52b164ca07ff04f2ab6737b6023bcadb8a5013cbb529724be62',
          'recovery': '845f14fabc84d678d13bbb5a28ff316cb027e3c922ae1c4f30970d284be6ef90'}
DRIVERS = ('scripted', 'uniform')
CELLS = [(d, r, i) for d in DRIVERS for r in (12, 64, 160, 320, 450) for i in (0, 70)]
SCHEDULE = [[78400 + i, *cell] for i, cell in enumerate(CELLS * 2)]
ARMS = ('epoch5', 'recovery', 'override')
POPULATION = 'fresh_synthetic_development_78400_78439_usable'
STATUS_KEYS = ('usable', 'terminal_before_release', 'terminal_during_delay', 'replay_mismatch')
TERMINAL_REASONS = {'terminal_before_release': 'engine ended during scripted/uniform prefix',
                    'terminal_during_delay': 'engine ended during idle delay'}
LATENCIES = ('decision_us_p50', 'decision_us_p95', 'callback_us')
FORWARD, LEFT, RIGHT = range(3)


class OneShot:
    def __init__(self, epoch5, recovery):
        self.epoch5 = epoch5
        self.recovery = recovery
        self.consultations = 0
        self.first = None

    def __call__(self, history):
        recovered = self.recovery(history)
        if self.first is not None:
            return recovered
        baseline = self.epoch5(history)
        self.consultations += 1
        if baseline == recovered:
            return recovered
        trigger = baseline == FORWARD and recovered in (LEFT, RIGHT)
        self.first = dict(decision=self.consultations, epoch5=baseline, recovery=recovered, triggered=trigger)
        return FORWARD if trigger else recovered


def test_rule():
    def actions(baseline, recovered):
        baseline = iter(baseline)
        recovered = iter(recovered)
        return OneShot(lambda _: next(baseline), lambda _: next(recovered))

    declined = actions([LEFT], [FORWARD, RIGHT])  # A later eligible forward proposal must not be consulted.
    assert [declined(None), declined(None)] == [FORWARD, RIGHT]
    assert declined.first == dict(decision=1, epoch5=LEFT, recovery=FORWARD, triggered=False)
    for turn in (LEFT, RIGHT):
        fresh = actions([RIGHT, FORWARD], [RIGHT, turn, LEFT])
        assert [fresh(None), fresh(None), fresh(None)] == [RIGHT, FORWARD, LEFT]
        assert fresh.first == dict(decision=2, epoch5=FORWARD, recovery=turn, triggered=True)
    same = actions([FORWARD, LEFT, RIGHT], [FORWARD, LEFT, RIGHT])
    assert [same(None) for _ in range(3)] == [FORWARD, LEFT, RIGHT]
    assert same.first is None and same.consultations == 3


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def save(path, data):
    with path.open('x') as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write('\n')


def preregistration():
    test_rule()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_available()
    assert CAP == 96 and vzd.__version__ == '1.3.3'
    assert Counter(tuple(row[1:]) for row in SCHEDULE) == dict.fromkeys(CELLS, 2)
    freeze = read_json(PREVIOUS / 'freeze.json')
    audit = read_json(AUDIT)['source_ledger']
    assert freeze['baseline_sha256'] == audit['eligible_checkpoints']['frozen_epoch5'] == HASHES['epoch5']
    assert freeze['selection'] == 'step256_only' and freeze['final']['recovery'] == dict(
        file=MODELS['recovery'].name, updates=256, sha256=HASHES['recovery'])
    assert audit['eligible_checkpoints']['recovery'] == HASHES['recovery']
    assert {arm: digest(path) for arm, path in MODELS.items()} == HASHES
    prof = provenance(SCHEDULE)
    assert audit['benchmark']['revision'] == prof['revision']
    assert audit['benchmark']['vizdoom'] == prof['vizdoom']
    assert audit['benchmark']['sha256'] == prof['sha256']
    return dict(benchmark=prof, protocol_sha256=digest(PROTOCOL), evaluator_sha256=digest(Path(__file__)),
                upstream_freeze_sha256=digest(PREVIOUS / 'freeze.json'), divergence_summary_sha256=digest(AUDIT),
                checkpoint_sha256=HASHES, torch=str(torch.__version__), numpy=np.__version__, torch_threads=1,
                cuda_hidden=True, rule_tests='pass', population=POPULATION, bootstrap_draws=10_000,
                bootstrap_seed=2027, gate='recovery CI low > 0 and epoch5 net pickups > 0')


def freeze(out):
    locked = preregistration()
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'freeze.json', locked)
    print(f"Frozen: {digest(out / 'freeze.json')}", flush=True)


def rollout(row, fixture_dir, policy):
    trace, latency = [], []
    with replay(row, fixture_dir) as game:
        start = game.tic
        for _ in range(CAP):
            history = game.history()
            before = game.tic
            then = perf_counter_ns()
            action = policy(history)
            latency.append((perf_counter_ns() - then) / 1000)
            reward = game.step(action)
            trace.append(dict(action=action, rgb_sha256=sha256(history.tobytes()).hexdigest(),
                              pre_tic=before, post_tic=game.tic, reward=reward,
                              goal_tic=game.goal_tic, native_end=game.end))
            if game.end:
                break
        assert 1 <= len(trace) <= CAP and start == row['anchor']['episode_tic']
        return dict(start_tic=start, start_rgb=row['observation_sha256'],
                    start_remaining_tics=row['anchor']['remaining_tics'], decisions=len(trace),
                    elapsed_tics=game.tic - start, outcome=game.end or 'decision_cap',
                    goal=game.goal_tic is not None,
                    tics_to_goal=None if game.goal_tic is None else game.goal_tic - start,
                    raw_return=sum(step['reward'] for step in trace),
                    decision_us_p50=float(np.median(latency)), decision_us_p95=float(np.percentile(latency, 95)),
                    callback_us=latency, trace=trace)


def assess_anchor(row, fixtures, models):
    baseline, recovery = (callback(models[arm]) for arm in ARMS[:2])
    override = OneShot(baseline, recovery)
    policies = {arm: rollout(row, fixtures, act) for arm, act in zip(ARMS, (baseline, recovery, override))}
    base, native, changed = (policies[arm]['trace'] for arm in ARMS)
    divergence = next((i for i, (b, n) in enumerate(zip(base, native)) if b['action'] != n['action']), None)
    if divergence is None:
        assert base == native and override.first is None and override.consultations == len(native)
    else:
        i = divergence
        assert base[:i] == native[:i] == changed[:i]
        for key in ('rgb_sha256', 'pre_tic'):
            assert base[i][key] == native[i][key] == changed[i][key]
        b, n = base[i]['action'], native[i]['action']
        expected = b == FORWARD and n in (LEFT, RIGHT)
        assert override.first == dict(decision=i + 1, epoch5=b, recovery=n, triggered=expected)
        assert changed[i]['action'] == (b if expected else n) and override.consultations == i + 1
    triggered = override.first is not None and override.first['triggered']
    if not triggered:
        stable = [{k: v for k, v in policies[arm].items() if k not in LATENCIES} for arm in ('recovery', 'override')]
        assert stable[0] == stable[1], 'No-trigger replay changed recovery trajectory'
    return dict(policies=policies, first_disagreement=override.first, triggered=triggered,
                consultations=override.consultations)


def summarize(entries):
    usable = [e for e in entries if e['status'] == 'usable']
    n = len(usable)
    drivers = np.array([e['driver'] for e in usable])
    rng = np.random.default_rng(2027)
    strata = [np.flatnonzero(drivers == driver) for driver in DRIVERS]
    assert all(len(group) for group in strata)
    samples = np.concatenate([rng.choice(group, (10_000, len(group))) for group in strata], axis=1)
    measures, goals, per_driver = [], {}, {}
    for arm in ARMS:
        rows = [e['policies'][arm] for e in usable]
        goals[arm] = np.array([r['goal'] for r in rows], dtype=np.int8)
        measures.append(dict(approach=arm, population=POPULATION, anchors=n, goals=int(goals[arm].sum()),
                             timeouts=sum(r['outcome'] in ('timeout', 'engine_timeout') for r in rows),
                             caps=sum(r['outcome'] == 'decision_cap' for r in rows),
                             median_policy_p95_us=float(np.median([r['decision_us_p95'] for r in rows]))))
        per_driver[arm] = {d: dict(anchors=int((drivers == d).sum()), goals=int(goals[arm][drivers == d].sum()))
                           for d in DRIVERS}
    comparisons = []
    for arm in ('recovery', 'epoch5'):
        delta = goals['override'] - goals[arm]
        low, high = np.quantile(delta[samples].mean(axis=1), [0.025, 0.975])
        comparisons.append(dict(comparator=arm, population=POPULATION, anchors=n, gained=int((delta == 1).sum()),
                                broken=int((delta == -1).sum()), net_pickups=int(delta.sum()),
                                difference=float(delta.mean()), bootstrap_low=float(low), bootstrap_high=float(high)))
    triggers = sum(e['triggered'] for e in usable)
    first_disagreements = sum(e['first_disagreement'] is not None for e in usable)
    statuses = {key: sum(e['status'] == key for e in entries) for key in STATUS_KEYS}
    assert len(entries) == len(SCHEDULE) and sum(statuses.values()) == len(entries)
    assert sum(int(e['triggered']) for e, d in zip(usable, goals['override'] - goals['recovery']) if d) == int(
        np.count_nonzero(goals['override'] - goals['recovery']))
    return dict(arm_results=measures, paired_results=comparisons, per_driver=per_driver,
                scheduled=len(entries), status_counts=statuses, triggers=triggers, trigger_fraction=triggers / n,
                first_disagreements=first_disagreements, no_trigger_replay_matches=n - triggers,
                gate_pass=comparisons[0]['bootstrap_low'] > 0 and comparisons[1]['net_pickups'] > 0)


async def publish(summary):
    receipts = {}
    specs = [('tinydoom-override-development-v1', 'One-shot override development performance', 'arm_results', 'approach'),
             ('tinydoom-override-paired-v1', 'Paired pickup changes with one-shot override', 'paired_results', 'comparator')]
    for name, title, key, index in specs:
        table = qualia.table(name, title=title)
        rows = summary[key]
        receipts[key] = await table.write(rows, row_ids=[row[index] for row in rows])
        print(f'{key}: {receipts[key]}', flush=True)
        captured = (await table.read())['rows']
        assert len(captured) == len(rows)
        wanted = {row[index]: row for row in rows}
        assert all(all(row[k] == value for k, value in wanted[row[index]].items()) for row in captured)
    return receipts


async def run(out, do_publish):
    started = monotonic()
    locked = read_json(out / 'freeze.json')
    assert locked == preregistration(), 'Frozen code, protocol, plan or inputs have changed'
    models = {arm: load_cpu(path) for arm, path in MODELS.items()}
    assert torch.get_num_threads() == locked['torch_threads']
    fixtures = out / 'fixtures'
    fixtures.mkdir(exist_ok=False)
    anchors, entries = [], []
    with (out / 'per-anchor.jsonl').open('x') as log:
        for spec in tqdm(SCHEDULE, desc='Paired verified handoffs'):
            if monotonic() - started > 705:
                raise TimeoutError('CPU time limit approached; no partial result advances')
            row = record(fixtures, *spec)
            anchors.append(row)
            entry = {key: row[key] for key in ('seed', 'driver', 'planned_release_limit', 'idle_decisions', 'status')}
            entry.update(anchor=row['anchor'], reason=TERMINAL_REASONS.get(row['status'], row.get('error')))
            if row['status'] == 'replay_mismatch':
                log.write(json.dumps(entry) + '\n')
                raise RuntimeError(entry)
            if row['status'] == 'usable':
                try:
                    entry.update(assess_anchor(row, fixtures, models))
                except (AssertionError, RuntimeError) as error:
                    entry.update(scoring_error=str(error))
                    log.write(json.dumps(entry) + '\n')
                    raise
            else:
                assert row['status'] in TERMINAL_REASONS and 'frames_file' not in row
            log.write(json.dumps(entry, allow_nan=False) + '\n')
            log.flush()
            entries.append(entry)
    manifest = fixtures / 'manifest.json'
    save(manifest, dict(schema=1, vizdoom=vzd.__version__, anchors=anchors))
    (fixtures / 'manifest.sha256').write_text(f'{digest(manifest)}  manifest.json\n')
    verified = load_manifest(manifest)['anchors']
    assert [[row[k] for k in ('seed', 'driver', 'planned_release_limit', 'idle_decisions')] for row in verified] == SCHEDULE
    saved = [json.loads(line) for line in (out / 'per-anchor.jsonl').read_text().splitlines()]
    assert saved == entries
    summary = summarize(saved)
    summary.update(freeze_sha256=digest(out / 'freeze.json'), manifest_sha256=digest(manifest),
                   per_anchor_sha256=digest(out / 'per-anchor.jsonl'), evaluation_seconds=monotonic() - started)
    save(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    if do_publish:
        save(out / 'table-receipts.json', await publish(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'run'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if args.stage == 'freeze':
        freeze(args.output)
    else:
        asyncio.run(run(args.output, args.publish))
