"""Development-only ceiling for changing a single move at handoff."""
import asyncio
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from audit_forward_proposals import RESULTS, MODEL, digest, verify, replay, record
from pixel_policy import callback, load_cpu
from test_feasible_forward import CELLS, CAP

OUT = RESULTS / 'live-policy-first-action-v1'
PLAN = [(78700 + i, *cell) for i, cell in enumerate(CELLS)]


def branch(row, fixtures, policy, first_action):
    with replay(row, fixtures) as game:
        start = game.tic
        fingerprint = sha256(game.history().tobytes()).hexdigest()
        greedy = policy(game.history())
        actions = []
        reward = 0.0
        for t in range(CAP):
            action = (greedy if first_action is None else first_action) if t == 0 else policy(game.history())
            actions.append(action)
            reward += game.step(action)
            if game.end:
                break
        pickup = None if game.goal_tic is None else game.goal_tic - start
        return dict(start_history=fingerprint, start_tic=start, greedy=greedy, goal=pickup is not None,
                    pickup_tics=pickup, capped_tics=CAP*4 if pickup is None else pickup,
                    elapsed_tics=game.tic-start, outcome=game.end or 'decision_cap', reward=reward, actions=actions)


async def main():
    policy_model = load_cpu(MODEL)
    policy = callback(policy_model)
    verify(policy_model, policy)
    fixtures = OUT / 'fixtures'
    fixtures.mkdir(parents=True, exist_ok=False)
    freeze = dict(schedule=PLAN, cap=CAP, checkpoint=digest(MODEL), source=digest(Path(__file__)),
                  first_actions=[0,1,2], continuation='frozen greedy epoch 5',
                  primary='best observed pickup minus greedy pickup, one paired observation per usable seed',
                  secondary='capped tics: minimum across branches minus greedy; failures assigned 384 tics',
                  bootstrap='10000 paired resamples of usable seeds, seed 2027; descriptive',
                  interpretation='hindsight ceiling for the first action only, not an implementable policy')
    (OUT/'freeze.json').write_text(json.dumps(freeze, indent=2)+'\n')
    rows, pairs = [], []
    for args in tqdm(PLAN, desc='Three-way handoff replay'):
        row = record(fixtures, *args)
        rows.append(row)
        assert row['status'] != 'replay_mismatch'
        if row['status'] != 'usable':
            continue
        branches = [branch(row, fixtures, policy, action) for action in range(3)]
        assert len({(r['start_history'], r['start_tic'], r['greedy']) for r in branches}) == 1
        assert [r['actions'][0] for r in branches] == list(range(3))
        greedy = branches[branches[0]['greedy']]
        assert greedy == branch(row, fixtures, policy, None)
        best = min(branches, key=lambda r: r['capped_tics'])
        pairs.append(dict(seed=row['seed'], driver=row['driver'], greedy_action=greedy['greedy'],
                          greedy_goal=greedy['goal'], any_goal=any(r['goal'] for r in branches),
                          greedy_capped_tics=greedy['capped_tics'], best_capped_tics=best['capped_tics'], branches=branches))
    status = dict(Counter(r['status'] for r in rows))
    n = len(pairs)
    gain = np.array([int(p['any_goal'])-int(p['greedy_goal']) for p in pairs])
    lo, hi = np.quantile(gain[np.random.default_rng(2027).integers(n,size=(10000,n))].mean(axis=1), [.025,.975])
    summary = dict(population='fresh_development_78700_78719_cap96', planned=len(rows), usable=n,
                   greedy_goals=sum(p['greedy_goal'] for p in pairs), any_action_goals=sum(p['any_goal'] for p in pairs),
                   rescued=int(gain.sum()), all_fail=sum(not p['any_goal'] for p in pairs),
                   all_succeed=sum(all(r['goal'] for r in p['branches']) for p in pairs),
                   forward_goals=sum(p['branches'][0]['goal'] for p in pairs),
                   left_goals=sum(p['branches'][1]['goal'] for p in pairs), right_goals=sum(p['branches'][2]['goal'] for p in pairs),
                   pickup_rate_gain=float(gain.mean()), bootstrap_low=float(lo), bootstrap_high=float(hi),
                   mean_capped_tic_difference=float(np.mean([p['best_capped_tics']-p['greedy_capped_tics'] for p in pairs])))
    path = OUT/'results.json'
    path.write_text(json.dumps(dict(status=status, fixtures=rows, pairs=pairs, summary=summary), indent=2, allow_nan=False)+'\n')
    assert json.loads(path.read_text())['summary'] == summary
    print(json.dumps(dict(status=status, summary=summary)), flush=True)
    import qualia
    table = qualia.table('tinydoom-first-action-ceiling-v1', title='Observed first-action pickup ceiling')
    print(await table.write([summary], row_ids=['fresh_78700_78719']), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
