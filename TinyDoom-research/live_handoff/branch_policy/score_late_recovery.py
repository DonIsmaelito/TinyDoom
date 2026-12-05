"""Compare privileged teacher takeover times on the five archived all-fail handoffs."""
import asyncio
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from score_first_action_ceiling import OUT as SOURCE, branch, verify, MODEL, RESULTS, digest
from pixel_policy import callback, load_cpu
from probe_stall_recovery import CAP, Maze, privileged_game, read_pose, replay, teacher_rollout

OUT = RESULTS / 'live-policy-late-recovery-verified'
OFFSETS = (0, 16, 32, 48)


def hypotheses(row, original, policy, maze):
    fixtures = SOURCE / 'fixtures'
    assert branch(row, fixtures, policy, None) == original, 'Archived greedy trace changed'
    checkpoints, rewards = {}, []
    with replay(row, fixtures) as game:
        for i, action in enumerate(original['actions']):
            if i in OFFSETS:
                checkpoints[i] = (i, game.history().copy(), game.labels(), tuple(read_pose(game.game)))
            assert policy(game.history()) == action
            rewards.append(game.step(action))
            if game.end:
                break
        assert abs(sum(rewards) - original['reward']) <= 1e-12
        assert (game.end or 'decision_cap') == original['outcome']
    results = []
    for i in OFFSETS:
        row_result = dict(seed=row['seed'], offset=i, available=i in checkpoints)
        if i in checkpoints:
            flag = checkpoints[i]
            trace, histories = teacher_rollout(row, fixtures, dict(actions=original['actions'], rewards=rewards), flag, maze)
            assert len(histories) == trace['decisions'] <= CAP - i
            np.testing.assert_array_equal(histories[0], flag[1])
            trace.pop('selection_us')
            pickup = trace['goal_tic'] is not None
            row_result.update(trace=trace, pickup=pickup, remaining_decisions=CAP-i,
                              remaining_engine_tics=flag[2]['remaining_tics'],
                              pickup_tics_from_handoff=trace['goal_tic']-original['start_tic'] if pickup else None)
        results.append(row_result)
    return results


async def main():
    model = load_cpu(MODEL)
    policy = callback(model)
    verify(model, policy)
    source = SOURCE / 'results.json'
    saved = json.loads(source.read_text())
    selected = [p for p in saved['pairs'] if not any(b['goal'] for b in p['branches'])]
    assert len(selected) == saved['summary']['all_fail'] == 5
    fixtures = {r['seed']: r for r in saved['fixtures']}
    OUT.mkdir(exist_ok=False)
    freeze = dict(source_sha=digest(source), policy_sha=digest(MODEL), code_sha=digest(Path(__file__)),
                  teacher_sha=digest(Path(__file__).with_name('route_teacher.py')), cap=CAP, offsets=OFFSETS,
                  seeds=[p['seed'] for p in selected], population='archived all-first-action-fail development cases')
    (OUT/'freeze.json').write_text(json.dumps(freeze, indent=2)+'\n')
    scout = privileged_game(selected[0]['seed'])
    try:
        maze = Maze(scout.get_state())
    finally:
        scout.close()
    results = [r for p in tqdm(selected, desc='Archived recovery cases')
               for r in hypotheses(fixtures[p['seed']], p['branches'][p['greedy_action']], policy, maze)]
    groups = {f'offset_{i}': [r for r in results if r['offset']==i] for i in OFFSETS}
    groups['any_late'] = [r for r in results if r['offset']>0]
    records = [dict(test=key, case_seeds=len(selected), eligible_seeds=len({r['seed'] for r in rows if r['available']}),
                    successful_seeds=len({r['seed'] for r in rows if r.get('pickup', False)})) for key, rows in groups.items()]
    output = OUT/'results.json'
    output.write_text(json.dumps(dict(records=records, per_branch=results), indent=2, allow_nan=False)+'\n')
    assert json.loads(output.read_text())['records'] == records
    print(records, flush=True)
    import qualia
    table = qualia.table('tinydoom-late-recovery-v1', title='Teacher recovery by takeover time on five all-fail starts')
    print(await table.write(records, row_ids=list(groups)), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
