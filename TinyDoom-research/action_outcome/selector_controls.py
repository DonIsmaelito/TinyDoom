"""Audit mobility/pickup scores against cheap, fixed handoff-choice controls."""
import argparse
import csv
import json
from pathlib import Path
import sqlite3

import numpy as np
import torch

from inputs import ARMS, SEEDS, population
from score import paired_interval


def descriptors(pop):
    batched = [torch.nn.functional.avg_pool2d(x.float(), 8).flatten(1).numpy()
               for x in pop.images.split(64)]
    return np.concatenate(batched).astype(np.float64)


def nearest_choices(train_x, train_goals, test):
    choices = []
    squared = (train_x ** 2).sum(axis=1)
    for start in range(0, len(test), 64):
        block = test[start:start+64]
        distances = (block ** 2).sum(axis=1)[:,None] + squared - 2 * block @ train_x.T
        closest = np.argsort(distances, axis=1, kind='stable')[:, :5]
        choices.extend(train_goals[closest].mean(axis=1).argmax(axis=1))
    return np.array(choices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('inputs','scores','metrics','out'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train = population(args.inputs, 'train')
    train_x, train_goals = descriptors(train), train.pickup.numpy()
    with args.scores.open() as stream:
        rows = list(csv.DictReader(stream))
    official = json.loads(args.metrics.read_text())
    db = (args.inputs/'forks.sqlite3').resolve()
    with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as con:
        cells = {seed:(split,driver,release,idle) for seed,split,driver,release,idle in con.execute(
            "SELECT seed,split,json_extract(labels,'$.driver'),json_extract(labels,'$.release'),"
            "json_extract(labels,'$.idle') FROM starts WHERE rgb_png IS NOT NULL")}
    report = {}
    pooled = []
    for split in ('validation_a','validation_b'):
        tests = population(args.inputs,split)
        block = [r for r in rows if r['split']==split]
        if [int(r['seed']) for r in block] != tests.seeds.tolist():
            raise ValueError('Unexpected score ordering')
        goals = tests.pickup.numpy().astype(int)
        choices = {'retrieval':nearest_choices(train_x,train_goals,descriptors(tests))}
        for kind in ('direct','auxiliary'):
            for name in [kind, *(f'{kind}_{seed}' for seed in SEEDS)]:
                choices[name]=np.array([np.argmax([float(r[f'{name}_pickup_{a}']) for a in ARMS]) for r in block])
        saved = []
        for i,seed in enumerate(tests.seeds):
            actual = [int(block[i]['actual_pickup_'+a].split('.')[0]) for a in ARMS]
            if actual != goals[i].tolist():
                raise ValueError('Archived native labels disagree')
            saved.append(dict(seed=int(seed),cell=cells[int(seed)],goals=goals[i],choices={k:v[i] for k,v in choices.items()}))
        report[split] = summarize(saved,official[split])
        pooled.extend(saved)
    report['pooled'] = summarize(pooled,official['pooled'])
    with args.out.open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write('\n')


def summarize(rows,official):
    cells = {}
    for i,row in enumerate(rows):
        cells.setdefault(row['cell'],[]).append(i)
    goals = np.array([r['goals'] for r in rows])
    take = np.arange(len(goals))
    lookup = goals[take,[r['choices']['retrieval'] for r in rows]]
    result = {}
    for name in rows[0]['choices']:
        choice=np.array([r['choices'][name] for r in rows])
        got=goals[take,choice]
        if name in official['models'] and got.sum()!=official['models'][name]['selected_pickups']:
            raise ValueError('Saved-score reproduction failed')
        expect = np.empty(len(choice))
        for idx in cells.values():
            weights=np.bincount(choice[idx],minlength=3)/len(idx)
            expect[idx]=goals[idx]@weights
        delta=got-goals[:,0]
        item=dict(pickups=int(got.sum()),gained=int((delta>0).sum()),lost=int((delta<0).sum()),
                  matched_mix_expected=float(expect.sum()),gain_over_mix=float((got-expect).mean()),
                  vs_continue=paired_interval(delta),vs_retrieval=paired_interval(got-lookup))
        for key,sign in [('first_rescue',1),('first_regression',-1)]:
            examples=np.flatnonzero(delta==sign)
            if len(examples):
                i=int(examples[0])
                item[key]=dict(seed=rows[i]['seed'],choice=ARMS[choice[i]],outcomes=goals[i].tolist())
        result[name]=item
    return result


if __name__=='__main__':
    main()
