"""Audit only the saved 78300–78339 handoffs with the three frozen CPU policies."""
import argparse
import asyncio
from collections import Counter, defaultdict
from itertools import combinations
import platform
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import vizdoom as vzd
from tqdm import tqdm

from collect_recovery_continuation import DEVELOPMENT
from pixel_policy import PixelPolicy, callback, load_cpu
from probe_stall_recovery import BENCHMARK, CAP, CHECKPOINT, ROOT, hash_bytes, hash_file, provenance, write_json
from environment import load_manifest, read_pose, replay
from verify_recovery_continuation import read_json

RUN = ROOT / 'TinyDoom-research/results/live-policy-recovery-continuation-v1'
PREP = ROOT / 'TinyDoom-research/results/live-policy-recovery-prep-v1'
OUT = RUN.with_name('live-policy-divergence-audit-v1')
MANIFEST = RUN / 'fixtures/manifest.json'
BASE, ROUTE, RECOVERY = ARMS = ('frozen_epoch5', 'route_only', 'recovery')
SETUP = ('seed', 'driver', 'planned_release_limit', 'idle_decisions')
NATIVE_FIELDS = ('anchor_id', 'seed', 'start_tic', 'start_rgb', 'start_remaining_tics', 'decisions',
                 'elapsed_tics', 'outcome', 'goal', 'tics_to_goal', 'raw_return')
SMOKE_SEED = 78300


def verify_sources():
    paired = read_json(RUN / 'paired-scores.json')
    summary = read_json(RUN / 'summary.json')
    freeze = read_json(RUN / 'freeze.json')
    plan = read_json(RUN / 'training-plan.json')
    start = read_json(RUN / 'evaluation-start.json')
    assert paired['decision_cap'] == CAP == 96 and len(DEVELOPMENT) == 40
    assert [spec[0] for spec in DEVELOPMENT] == list(range(78300, 78340))
    meta = provenance(DEVELOPMENT)
    meta['schedule'] = [list(spec) for spec in meta['schedule']]
    assert start['benchmark'] == meta and plan['development'] == meta['schedule']
    assert start['cuda_hidden'] and start['torch_threads'] == 1
    seals = {
        RUN / 'paired-scores.json': summary['paired_scores_sha256'],
        RUN / 'freeze.json': summary['frozen_sha256'],
        RUN / 'training-plan.json': freeze['training_plan_sha256'],
        RUN / 'cuda-smoke.json': freeze['cuda_smoke_sha256'],
        RUN / 'batch-schedule.npz': plan['batch_schedule_sha256'],
        MANIFEST: paired['manifest_sha256'],
        CHECKPOINT: freeze['baseline_sha256'],
        **{ROOT / path: digest for path, digest in plan['inputs'].items()},
    }
    assert summary['manifest_sha256'] == seals[MANIFEST]
    assert start['freeze_sha256'] == seals[RUN / 'freeze.json']
    assert freeze['selection'] == 'step256_only' and plan['updates'] == 256
    assert set(freeze['final']) == {ROUTE, RECOVERY}
    checkpoints = {BASE: CHECKPOINT}
    for arm, item in freeze['final'].items():
        assert item['file'] == f'{arm}-step256.pt' and item['updates'] == 256
        checkpoints[arm] = RUN / item['file']
        seals[checkpoints[arm]] = item['sha256']
    for path, digest in seals.items():
        assert hash_file(path) == digest, path
    anchors = load_manifest(MANIFEST)['anchors']
    assert [tuple(row[key] for key in SETUP) for row in anchors] == DEVELOPMENT
    counts = Counter(row['status'] for row in anchors)
    assert summary['status_counts'] == {key: counts[key] for key in summary['status_counts']}
    assert summary['scheduled'] == len(anchors) and counts['replay_mismatch'] == 0
    usable = {row['seed']: row for row in anchors if row['status'] == 'usable'}
    source = paired['policies']
    assert set(source) == set(ARMS)
    for arm in ARMS:
        assert [row['seed'] for row in source[arm]] == list(usable)
        saved_summary = next(row for row in summary['summaries'] if row['approach'] == arm)
        assert saved_summary['anchors'] == len(usable)
        assert saved_summary['goals'] == sum(row['goal'] for row in source[arm])
        for saved in source[arm]:
            row = usable[saved['seed']]
            assert saved['driver'] == row['driver'] and saved['start_rgb'] == row['observation_sha256']
            assert saved['start_tic'] == row['anchor']['episode_tic']
            assert saved['start_remaining_tics'] == row['anchor']['remaining_tics']
            assert 1 <= saved['decisions'] <= CAP
            assert saved['goal'] == (saved['tics_to_goal'] is not None)
    scores = {arm: {row['seed']: row for row in source[arm]} for arm in ARMS}
    discordant = {seed: [arm for arm in ARMS[1:] if scores[arm][seed]['goal'] != scores[BASE][seed]['goal']]
                  for seed in usable}
    ledger = {'benchmark': meta, 'verified_files': {str(path.relative_to(ROOT)): sha for path, sha in seals.items()},
              'audit_sha256': hash_file(Path(__file__)),
              'runtime': {'machine': platform.machine(), 'torch': str(torch.__version__),
                          'recorded_torch': start['pytorch'], 'vizdoom': vzd.__version__, 'torch_threads': 1},
              'status_counts': summary['status_counts'], 'summary_sha256': hash_file(RUN / 'summary.json'),
              'pairs_by_seed': {seed: arms for seed, arms in discordant.items() if arms},
              'eligible_checkpoints': {arm: seals[path] for arm, path in checkpoints.items()}}
    return checkpoints, usable, scores, ledger


@torch.inference_mode()
def logits(model, history):
    return model(PixelPolicy.pixels(torch.from_numpy(history)[None]))[0].tolist()


def rollout(row, act, *, reference=None, frames=None, swap_at=None, change_to=None):
    trace, histories = [], []
    raw = 0.0
    with replay(row, MANIFEST.parent) as game:
        start = game.tic
        for i in range(CAP):
            history = game.history()
            expected_prefix = reference is not None and i <= swap_at
            if expected_prefix:
                assert np.array_equal(history, frames[i]), (row['seed'], i, 'forced replay bytes')
            else:
                histories.append(history)
            greedy = act(history)
            if expected_prefix:
                assert greedy == reference[i]['action'], (row['seed'], i, 'greedy control')
                action = change_to if i == swap_at else reference[i]['action']
            else:
                action = greedy
            before = game.labels()
            pose = tuple(read_pose(game.game))
            reward = game.step(action)
            raw += reward
            record = dict(decision=i, action=action, greedy_action=greedy,
                          rgb_sha256=hash_bytes(history.tobytes()), pre_tic=before['episode_tic'],
                          pre_remaining_tics=before['remaining_tics'], pre_pose=pose, reward=reward,
                          post_tic=game.tic, post_motion=game.motion if not game.end else None,
                          post_pose=tuple(read_pose(game.game)) if not game.end else None,
                          pickup_tic=game.goal_tic, native_end=game.end)
            if expected_prefix and i < swap_at:
                assert reference[i] == record, (row['seed'], i, 'forced replay metadata')
            trace.append(record)
            if game.end:
                break
        outcome = dict(anchor_id=row.get('id', str(row['seed'])), seed=row['seed'], start_tic=start,
                       start_rgb=row['observation_sha256'], start_remaining_tics=row['anchor']['remaining_tics'],
                       decisions=len(trace), elapsed_tics=game.tic - start, outcome=game.end or 'decision_cap',
                       goal=game.goal_tic is not None,
                       tics_to_goal=None if game.goal_tic is None else game.goal_tic - start, raw_return=raw)
    return outcome, trace, histories


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x['action'] != y['action']), None)


def audit_anchor(row, models, saved, pairs):
    seed = row['seed']
    actions = {arm: callback(model) for arm, model in models.items()}
    natives, histories = {}, {}
    for arm, act in actions.items():
        actual, trace, histories[arm] = rollout(row, act)
        assert actual == {k: saved[arm][seed][k] for k in NATIVE_FIELDS}, (seed, arm, actual)
        natives[arm] = {'outcome': actual, 'trace': trace}
    base_trace = natives[BASE]['trace']
    first = {arm: first_difference(base_trace, natives[arm]['trace']) for arm in ARMS[1:]}
    common = (first[ROUTE] == first[RECOVERY] and first[ROUTE] is not None and
              natives[ROUTE]['trace'][first[ROUTE]]['action'] == natives[RECOVERY]['trace'][first[RECOVERY]]['action'])
    anchor = dict(seed=seed, driver=row['driver'], common_first_alternative=common,
                  first_vs_epoch5=first, natives=natives, pairs={})
    contexts = {}
    for arm in pairs:
        i = first[arm]
        assert i is not None, (seed, arm, 'discordance without a distinct action')
        trace = natives[arm]['trace']
        for step in range(i + 1):
            assert np.array_equal(histories[BASE][step], histories[arm][step]), (seed, arm, step)
            if step < i:
                assert base_trace[step] == trace[step], (seed, arm, step)
        context = histories[BASE][i]
        contexts[f'{seed}_{arm}'] = context
        scores = {name: logits(model, context) for name, model in models.items()}
        for name in (BASE, arm):
            assert int(np.argmax(scores[name])) == natives[name]['trace'][i]['action']
        branches = {}
        for controller, donor in ((BASE, arm), (arm, BASE)):
            outcome, steps, _ = rollout(row, actions[controller], reference=natives[controller]['trace'],
                                        frames=histories[controller], swap_at=i,
                                        change_to=natives[donor]['trace'][i]['action'])
            assert steps[i]['action'] != steps[i]['greedy_action'] and len(steps) <= CAP
            branches[controller] = {'outcome': outcome, 'trace': steps}
        anchor['pairs'][arm] = dict(decision=i, context_sha256=hash_bytes(context.tobytes()), logits=scores,
                                    steps_remaining=CAP - i, byte_prefix_decisions=i + 1,
                                    native_step={name: natives[name]['trace'][i] for name in (BASE, arm)},
                                    swaps=branches)
    return anchor, contexts


def label_neighbors(contexts):
    seal = read_json(PREP / 'verified-recovery.json')
    assert seal['replay_gate']
    assert hash_file(PREP / 'episodes.jsonl') == seal['episodes_sha256']
    assert hash_file(PREP / 'fixtures/manifest.json') == seal['manifest_sha256']
    frames, meta, exact = [], [], defaultdict(list)
    for branch in seal['training']:
        seed = branch['seed']
        assert 78200 <= seed <= 78239 and branch['file'] == f'teacher-{seed}.npz'
        path = PREP / 'labels' / branch['file']
        assert hash_file(path) == branch['sha256']
        n = branch['eligible']
        with np.load(path, allow_pickle=False) as data:
            rgb, actions = data['rgb'][:n], data['action'][:n]
            assert data['successful'].item() and rgb.shape == (n, 4, 64, 64, 3) and rgb.dtype == np.uint8
            assert np.bincount(actions, minlength=3).tolist() == branch['actions']
            for i, (image, action) in enumerate(zip(rgb, actions, strict=True)):
                digest = hash_bytes(image.tobytes())
                item = {'seed': seed, 'index': i, 'action': int(action), 'sha256': digest}
                exact[digest].append(item)
                meta.append(item)
            frames.append(rgb)
    assert len(meta) == seal['eligible_labels']
    pixels = np.concatenate(frames).reshape(len(meta), -1).astype(np.int16)
    labels = np.array([item['action'] for item in meta])
    seeds = np.array([item['seed'] for item in meta])
    exact_conflicts = [items for items in exact.values() if len({item['action'] for item in items}) > 1]
    nearest = {}
    for key, image in contexts.items():
        d = np.abs(pixels - image.ravel()).mean(axis=1)
        indices = [int(np.argmin(np.where(labels == action, d, np.inf))) for action in range(3)]
        nearest[key] = [{**meta[i], 'mae_8bit': float(d[i])} for i in indices]
    # Closest differently labeled teacher frames across different branches, one pair per action contrast.
    close_cross_branch = []
    for left, right in combinations(range(3), 2):
        best = (np.inf, -1, -1)
        target = np.flatnonzero(labels == right)
        for i in np.flatnonzero(labels == left):
            candidates = target[seeds[target] != seeds[i]]
            d = np.abs(pixels[candidates] - pixels[i]).mean(axis=1)
            j = int(d.argmin())
            best = min(best, (float(d[j]), int(i), int(candidates[j])))
        distance, i, j = best
        close_cross_branch.append(dict(left=meta[i], right=meta[j], mae_8bit=distance,
                                      changed_fraction=float(np.mean(pixels[i] != pixels[j]))))
    return dict(labels=len(meta), branches=len(seal['training']), distinct_histories=len(exact),
                exact_conflicts=exact_conflicts, cross_branch_neighbors=close_cross_branch,
                disagreement_neighbors=nearest)


def case_records(audits, population):
    rows = []
    for anchor in audits:
        for arm, pair in anchor['pairs'].items():
            natives = {name: anchor['natives'][name]['outcome']['goal'] for name in (BASE, arm)}
            swapped = {name: pair['swaps'][name]['outcome']['goal'] for name in (BASE, arm)}
            rows.append(dict(seed=anchor['seed'], driver=anchor['driver'], comparator=arm,
                             population='saved_recovery_development_discordant_pair', usable_starts=population,
                             first_disagreement=pair['decision'], epoch5_action=pair['native_step'][BASE]['action'],
                             continuation_action=pair['native_step'][arm]['action'],
                             common_first_alternative=anchor['common_first_alternative'], native_verified=True,
                             epoch5_native_goal=natives[BASE], continuation_native_goal=natives[arm],
                             epoch5_swap_goal=swapped[BASE], continuation_swap_goal=swapped[arm],
                             epoch5_goal_delta=int(swapped[BASE]) - int(natives[BASE]),
                             continuation_goal_delta=int(swapped[arm]) - int(natives[arm])))
    return rows


async def publish(rows, labels):
    import qualia
    table = qualia.table('tinydoom-policy-divergence-audit-v1', title='First-action swaps at discordant handoffs')
    result = await table.write(rows, row_ids=[f"{r['seed']}:{r['comparator']}" for r in rows])
    snapshot = await table.read()
    assert len(snapshot['rows']) == len(rows)
    print('CASE TABLE:', result, flush=True)
    neighbors = qualia.table('tinydoom-policy-divergence-label-neighbors-v1', title='Conflicting recovery-label neighbors')
    records = [dict(action_a=r['left']['action'], action_b=r['right']['action'], seed_a=r['left']['seed'],
                    seed_b=r['right']['seed'], mae_8bit=r['mae_8bit'], changed_fraction=r['changed_fraction'],
                    eligible_labels=labels['labels'], distinct_histories=labels['distinct_histories'],
                    exact_conflicting_histories=len(labels['exact_conflicts'])) for r in labels['cross_branch_neighbors']]
    result = await neighbors.write(records, row_ids=[f"{r['action_a']}:{r['action_b']}" for r in records])
    print('LABEL TABLE:', result, flush=True)


def main(args):
    started = monotonic()
    assert not torch.cuda.is_available() and vzd.__version__ == '1.3.3'
    assert args.out.resolve().is_relative_to(OUT.resolve()), 'Use the separate audit output tree'
    checkpoints, usable, saved, ledger = verify_sources()
    models = {name: load_cpu(path) for name, path in checkpoints.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / ('smoke.json' if args.smoke else 'summary.json')
    assert not target.exists(), target
    if args.smoke:
        seeds = [SMOKE_SEED]
    elif args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = list(ledger['pairs_by_seed'])
    assert all(seed in ledger['pairs_by_seed'] for seed in seeds)
    assert not args.publish or (not args.smoke and args.seed is None)
    audits, contexts = [], {}
    for seed in tqdm(seeds, desc='Replaying discordant handoffs'):
        anchor, frames = audit_anchor(usable[seed], models, saved, ledger['pairs_by_seed'][seed])
        if args.smoke:
            repeated, again = audit_anchor(usable[seed], models, saved, ledger['pairs_by_seed'][seed])
            assert repeated == anchor and all(np.array_equal(frames[k], again[k]) for k in frames)
        audits.append(anchor)
        contexts.update(frames)
    rows = case_records(audits, len(usable))
    np.savez_compressed(args.out / ('smoke-contexts.npz' if args.smoke else 'contexts.npz'), **contexts)
    write_json(args.out / ('smoke-traces.json' if args.smoke else 'traces.json'), audits)
    contrasts = {arm: Counter((r['epoch5_native_goal'], r['epoch5_goal_delta'], r['continuation_goal_delta'])
                              for r in rows if r['comparator'] == arm) for arm in ARMS[1:]}
    summary = dict(source_ledger=ledger, audited_starts=len(seeds), usable_starts=len(usable), pairs=len(rows),
                   common_alternative_seeds=[a['seed'] for a in audits if a['common_first_alternative']],
                   contrast_counts={arm: {str(key): value for key, value in counts.items()}
                                    for arm, counts in contrasts.items()}, records=rows)
    if not args.smoke and args.seed is None:
        neighbors = label_neighbors(contexts)
        write_json(args.out / 'label-neighbors.json', neighbors)
        if args.publish:
            asyncio.run(publish(rows, neighbors))
    summary['elapsed_seconds'] = monotonic() - started
    write_json(target, summary)
    print(f"verified {len(seeds)} starts, {len(rows)} pairs in {summary['elapsed_seconds']:.1f}s: {contrasts}")
    for row in rows:
        print(row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    select = parser.add_mutually_exclusive_group()
    select.add_argument('--smoke', action='store_true')
    select.add_argument('--seed', type=int)
    parser.add_argument('--publish', action='store_true')
    main(parser.parse_args())
