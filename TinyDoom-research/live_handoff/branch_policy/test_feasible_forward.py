"""Prospective development-only single-action test with the same downstream epoch-5 policy."""
import asyncio
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from audit_forward_proposals import RESULTS, MODEL, digest, verify, replay, record, MixedPolicy
from pixel_policy import callback, load_cpu

OUT = RESULTS / 'live-policy-feasible-forward-v1'
CAP = 96
OFFSETS = (0, 16, 32)
CELLS = tuple(product(('scripted', 'uniform'), (12, 64, 160, 320, 450), (0, 70)))
PLAN = [(78600+i, *cell) for i, cell in enumerate(CELLS)]


def classify(game):
    if game.goal_tic is not None:
        return 'feasible'
    if game.end:
        return 'terminal_forward'
    return {'forward': 'feasible', 'wall_blocked': 'blocked'}[game.motion]


def restore(game, probe):
    for action in probe['prefix']:
        game.step(action)
        assert not game.end
    assert game.labels() == probe['state']
    assert sha256(game.history().tobytes()).hexdigest() == probe['history_sha']


def select(row, fixtures, policy):
    driver = MixedPolicy(np.random.default_rng(row['seed'] + 100000))
    probes, prefix = [], []
    with replay(row, fixtures) as game:
        for i in range(max(OFFSETS)+1):
            if i in OFFSETS:
                history = game.history()
                action = policy(history)
                if action != 0:
                    probes.append(dict(offset=i, action=action, prefix=prefix.copy(), state=game.labels(),
                                       history_sha=sha256(history.tobytes()).hexdigest()))
            applied = driver.next_action()
            game.step(applied)
            prefix.append(applied)
            if game.end:
                break
            if game.motion == 'wall_blocked':
                driver.blocked()
    selected = {}
    for probe in probes:
        with replay(row, fixtures) as game:
            restore(game, probe)
            game.step(0)
            category = classify(game)
        if category in ('feasible', 'blocked'):
            selected.setdefault(category, probe)
        probe['category'] = category
    return probes, selected


def score(row, fixtures, probe, policy, forced):
    budget = CAP - probe['offset']
    with replay(row, fixtures) as game:
        restore(game, probe)
        start = game.tic
        reward = 0.0
        actions = []
        for i in range(budget):
            action = policy(game.history())
            if i == 0:
                assert action == probe['action']
                if forced:
                    action = 0
            reward += game.step(action)
            actions.append(action)
            if game.end:
                break
        pickup = None if game.goal_tic is None else game.goal_tic - start
        return dict(goal=pickup is not None, pickup_tics=pickup, capped_tics=budget*4 if pickup is None else pickup,
                    outcome=game.end or 'decision_cap', actions=actions, elapsed_tics=game.tic-start, raw_return=reward)


def summarize(pairs):
    result = []
    for category in ('feasible', 'blocked'):
        rows = [p for p in pairs if p['category'] == category]
        if not rows:
            continue
        original = np.array([p['normal']['goal'] for p in rows], dtype=int)
        forced = np.array([p['forced']['goal'] for p in rows], dtype=int)
        difference = forced-original
        n = len(rows)
        draws = np.random.default_rng(2027).integers(n, size=(10000,n))
        low, high = np.quantile(difference[draws].mean(axis=1), [.025,.975])
        result.append(dict(category=category, seeds=n, normal_goals=int(original.sum()), forced_goals=int(forced.sum()),
                           gained=int((difference>0).sum()), lost=int((difference<0).sum()),
                           goal_difference=float(difference.mean()), bootstrap_low=float(low), bootstrap_high=float(high),
                           mean_capped_tic_difference=float(np.mean([p['forced']['capped_tics']-p['normal']['capped_tics'] for p in rows]))))
    return result


async def main():
    model = load_cpu(MODEL)
    policy = callback(model)
    verify(model, policy)
    fixtures = OUT / 'fixtures'
    fixtures.mkdir(parents=True, exist_ok=False)
    freeze = dict(schedule=PLAN, probe_offsets=OFFSETS, original_cap=CAP, checkpoint=digest(MODEL),
                  source=digest(Path(__file__)), selection='first turn proposal per feasibility stratum, per seed, without rollout outcome selection',
                  primary='paired pickup difference on forward-feasible states; advance only with positive lower 95% bootstrap endpoint',
                  secondary='mean paired capped pickup tics and blocked-forward negative control', bootstrap_seed=2027)
    (OUT/'freeze.json').write_text(json.dumps(freeze, indent=2)+'\n')
    rows, searches, pairs = [], [], []
    for args in tqdm(PLAN, desc='Prescheduled paired replays'):
        row = record(fixtures, *args)
        rows.append(row)
        assert row['status'] != 'replay_mismatch'
        if row['status'] != 'usable':
            continue
        probes, selected = select(row, fixtures, policy)
        searches.append(dict(seed=row['seed'], probes=probes))
        for category, probe in selected.items():
            normal = score(row, fixtures, probe, policy, False)
            forced = score(row, fixtures, probe, policy, True)
            assert normal['actions'][0] == probe['action'] != forced['actions'][0] == 0
            if not any(p['category']==category for p in pairs):
                assert normal == score(row, fixtures, probe, policy, False)
                assert forced == score(row, fixtures, probe, policy, True)
            pairs.append(dict(seed=row['seed'], category=category, probe=probe, normal=normal, forced=forced))
    records = summarize(pairs)
    status = dict(Counter(r['status'] for r in rows))
    payload = dict(status=status, no_feasible_trigger=status.get('usable',0)-sum(p['category']=='feasible' for p in pairs),
                   fixtures=rows, searches=searches, pairs=pairs, summary=records)
    path = OUT/'results.json'
    path.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    assert json.loads(path.read_text())['summary']==records
    print(json.dumps({k:payload[k] for k in ('status','no_feasible_trigger','summary')}, indent=2), flush=True)
    if records:
        import qualia
        table = qualia.table('tinydoom-feasible-forward-intervention-v1', title='Paired effect of forcing one forward action')
        print(await table.write(records, row_ids=[r['category'] for r in records]), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
