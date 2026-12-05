"""Apply the frozen layout-paired scoring rules to a completed seed schedule."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from score_frozen import ActionConditionedUNet, score


def layout_interval(rows, key):
    groups = {}
    for row in rows:
        groups.setdefault(row['layout'], []).append(float(row[key]))
    means = np.array([np.mean(group) for group in groups.values()])
    rng = np.random.default_rng(1705)
    draws = rng.choice(means, (10000, len(means)), replace=True).mean(axis=1)
    return [float(means.mean()), *np.quantile(draws, [.025, .975]).tolist()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forks', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.forks/'manifest.json').read_text())
    with args.scores.open() as stream:
        learned = list(csv.DictReader(stream))
    by_key = {(int(row['seed']), int(row['horizon'])): row for row in learned}
    if len(learned) != len(by_key):
        raise ValueError('Duplicate seed and horizon')
    torch.set_num_threads(2)
    torch.manual_seed(17)
    random_net = ActionConditionedUNet().eval()
    stops = {}
    grouped = {1: [], 5: [], 10: []}
    scheduled = manifest['rows']
    expected = list(range(manifest['first_seed'], manifest['first_seed'] + manifest['count']))
    if [x['seed'] for x in scheduled] != expected:
        raise ValueError('Incomplete seed schedule')
    for item in scheduled:
        if item['status'] != 'saved':
            continue
        path = args.forks / f'{item["seed"]}.npz'
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f'Corrupt fork file {path}')
        with np.load(path, allow_pickle=False) as data:
            for arm, reason in zip(('forward','left','right'), data['stops'], strict=True):
                counts = stops.setdefault(arm, {})
                counts[str(reason)] = counts.get(str(reason), 0) + 1
            for rand in score(random_net, data, item['seed'], item['layout']):
                row = by_key.pop((rand['seed'], rand['horizon']))
                if row['layout'] != item['layout']:
                    raise ValueError('Layout mismatch')
                row['random_gap'] = rand['left_right_swap_gap']
                row['gap_vs_random'] = float(row['left_right_swap_gap']) - row['random_gap']
                grouped[rand['horizon']].append(row)
    if by_key:
        raise ValueError('Unexpected scores')
    summary = dict(scheduled=len(scheduled), prefix_terminal=sum(x['status']=='prefix_terminal' for x in scheduled),
                   arm_stops=stops, horizons={})
    for horizon, rows in grouped.items():
        if not rows:
            continue
        metrics = {key:layout_interval(rows, key) for key in ('left_right_swap_gap','gap_vs_random','random_gap',
                       'pixel_mae','persistence_mae','persistence_advantage','changed_fraction')}
        summary['horizons'][horizon] = dict(complete=len(rows), layouts=len({r['layout'] for r in rows}),
                                            mean_and_paired_layout_ci=metrics)
    with args.out.open('x') as dest:
        json.dump(summary, dest, indent=2, allow_nan=False)
        dest.write('\n')


if __name__ == '__main__':
    main()
