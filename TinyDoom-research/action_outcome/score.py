"""Paired scores for the fixed three-way choice at handoff."""
import csv
import json

import numpy as np
import torch

from inputs import ARMS, SEEDS
from models import OutcomeModel, baseline_delta, clearance_features


@torch.no_grad()
def predict(pop, models, kind, seed):
    net = OutcomeModel().eval()
    net.load_state_dict(torch.load(models / f'{kind}-{seed}.pt', weights_only=True, map_location='cpu'))
    travel, pickup = [], []
    for images in pop.images.split(64):
        dist, logits, _ = net(images)
        travel.append(dist.numpy() * 192)
        pickup.append(logits.sigmoid().numpy())
    return np.concatenate(travel), np.concatenate(pickup)


def paired_interval(difference):
    values = np.asarray(difference, dtype=float)
    if not len(values):
        return None
    rng = np.random.default_rng(4869)
    boot = np.concatenate([rng.choice(values, (200, len(values)), replace=True).mean(axis=1)
                           for _ in range(50)])
    return [float(values.mean()), *np.quantile(boot, [.025, .975]).tolist()]


def movement(delta, actual):
    valid = np.isfinite(actual)
    material = valid & (abs(actual) >= 8)
    hit = (np.sign(delta[material]) * np.sign(actual[material]) + 1) / 2
    # Half credit and expected regret of a fair coin on a predicted tie.
    regret = np.maximum(0, -np.sign(delta[valid]) * actual[valid])
    ties = delta[valid] == 0
    regret[ties] = abs(actual[valid][ties]) / 2
    return hit, regret


def mean(x):
    return float(np.mean(x)) if len(x) else None


def stats(rows):
    goals = rows['actual_pickup']
    actual = rows['actual_travel'][:, 1] - rows['actual_travel'][:, 2]
    sample = np.arange(len(actual))
    out = dict(eligible=len(actual), complete_pairs=int(np.isfinite(actual).sum()),
               material_pairs=int((abs(actual) >= 8).sum()), discordant=int((np.ptp(goals, axis=1) > 0).sum()),
               fixed_pickups=dict(zip(ARMS, goals.sum(axis=0).astype(int).tolist())),
               oracle_pickups=int(goals.max(axis=1).sum()),
               random_turn_expected_pickups=float(goals[:, 1:].mean(axis=1).sum()), models={})
    hits, regrets, collected = {}, {}, {}
    for name in rows['names']:
        delta = rows['baseline'] if name == 'baseline' else rows[name+'_travel'][:, 1] - rows[name+'_travel'][:, 2]
        hits[name], regrets[name] = movement(delta, actual)
        item = dict(material_accuracy=mean(hits[name]), mean_travel_regret=mean(regrets[name]))
        if name != 'baseline':
            probabilities = rows[name+'_pickup']
            chosen = probabilities.argmax(axis=1)
            collected[name] = goals[sample, chosen]
            scores, counts = np.zeros(len(goals)), np.zeros(len(goals))
            for i, j in ((0, 1), (0, 2), (1, 2)):
                truth = goals[:, i] - goals[:, j]
                differs = truth != 0
                diff = probabilities[:, i] - probabilities[:, j]
                scores += differs * (.5 + .5 * np.sign(diff) * np.sign(truth))
                counts += differs
            item.update(selected_pickups=int(collected[name].sum()), choices=np.bincount(chosen, minlength=3).tolist(),
                        discordant_pickup_rank=mean(scores[counts > 0] / counts[counts > 0]),
                        pickup_gain_vs_continue=paired_interval(collected[name]-goals[:, 0]),
                        pickup_gain_vs_random_turn=paired_interval(collected[name]-goals[:, 1:].mean(axis=1)))
        out['models'][name] = item
    out['movement_accuracy_deltas'] = {
        f'{a}_vs_{b}': paired_interval(hits[a]-hits[b])
        for a,b in [('direct','baseline'), ('auxiliary','baseline'), ('auxiliary','direct')]}
    out['pickup_delta_aux_vs_direct'] = paired_interval(collected['auxiliary']-collected['direct'])
    return out


def add_counts(report, scheduled, stops):
    report['scheduled'] = scheduled
    report['excluded_before_handoff'] = scheduled - report['eligible']
    report['incomplete_motion_pairs'] = report['eligible'] - report['complete_pairs']
    report['arm_stop_counts'] = {}
    for i, arm in enumerate(ARMS):
        values, counts = np.unique(stops[:, i], return_counts=True)
        report['arm_stop_counts'][arm] = dict(zip(values.tolist(), counts.tolist()))


def evaluate(blocks, inputs, baseline, models, outdir):
    outdir.mkdir(parents=True, exist_ok=False)
    by_block, report = [], {}
    with (outdir/'predictions.csv').open('w', newline='') as stream:
        writer = None
        for split, pop in blocks.items():
            rows = dict(actual_pickup=pop.pickup.numpy(), actual_travel=pop.travel.numpy(),
                        baseline=baseline_delta(clearance_features(inputs, pop), baseline))
            names = ['baseline']
            for kind in ('direct','auxiliary'):
                for seed in SEEDS:
                    name = f'{kind}_{seed}'
                    names.append(name)
                    rows[name+'_travel'], rows[name+'_pickup'] = predict(pop, models, kind, seed)
                names.append(kind)
                for target in ('travel','pickup'):
                    rows[kind+'_'+target] = np.mean([rows[f'{kind}_{s}_{target}'] for s in SEEDS], axis=0)
            for i, game_seed in enumerate(pop.seeds):
                record = dict(split=split, seed=int(game_seed), clearance_left_minus_right=float(rows['baseline'][i]))
                for key, values in rows.items():
                    if key == 'baseline':
                        continue
                    record.update({f'{key}_{arm}': float(v) if np.isfinite(v) else ''
                                   for arm,v in zip(ARMS, values[i], strict=True)})
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
            by_block.append(rows)
            report[split] = stats(dict(rows, names=names))
            add_counts(report[split], pop.scheduled, pop.stops)
    merged = {key: np.concatenate([r[key] for r in by_block]) for key in by_block[0]}
    pooled = stats(dict(merged, names=names))
    add_counts(pooled, sum(pop.scheduled for pop in blocks.values()),
               np.concatenate([pop.stops for pop in blocks.values()]))
    report['pooled'] = pooled
    if set(blocks) == {'validation_a','validation_b'}:
        decisions = {}
        for kind in ('direct','auxiliary'):
            contrast = f'{kind}_vs_baseline'
            motion = (all(report[b]['movement_accuracy_deltas'][contrast][0] >= .05 for b in blocks)
                      and pooled['movement_accuracy_deltas'][contrast][1] > 0
                      and pooled['models'][kind]['mean_travel_regret'] <= .9 * pooled['models']['baseline']['mean_travel_regret'])
            nav = all(report[b]['models'][kind][comparison][0] >= .05 for b in blocks for comparison in
                      ('pickup_gain_vs_continue','pickup_gain_vs_random_turn'))
            nav &= all(pooled['models'][kind][comparison][1] > 0 for comparison in
                       ('pickup_gain_vs_continue','pickup_gain_vs_random_turn'))
            decisions[kind] = dict(movement_gate=bool(motion), offline_pickup_gate=bool(nav))
        decisions['credit_auxiliary_for_movement'] = bool(decisions['auxiliary']['movement_gate'] and
                                                          pooled['movement_accuracy_deltas']['auxiliary_vs_direct'][1] > 0)
        report['decision'] = decisions
    (outdir/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
