"""Count which players solve the same native-engine starts and which benefit from extra time."""
import argparse
import json
from pathlib import Path


def summarize(rows):
    if [r['seed'] for r in rows] != list(range(412000,412100)):
        raise ValueError('Expected the complete fresh panel, in seed order')
    usable = [r for r in rows if r['status']=='usable']
    methods = list(usable[0]['runs'])
    learned = set(methods)-{'teacher', 'script'}
    if len(methods)!=11 or 'epoch5' not in learned:
        raise ValueError('Incomplete player list')
    by_cap = {}
    for cap in (96, 525):
        winners = {k:set() for k in methods}
        for row in usable:
            if row['runs'].keys()!=winners.keys():
                raise ValueError('Player mismatch')
            for k,run in row['runs'].items():
                pickup = run['pickup']
                if pickup is not None:
                    if not 1<=pickup<=run['decisions']<=525:
                        raise ValueError('Invalid pickup timing')
                    if pickup<=cap:
                        winners[k].add(row['seed'])
        union = set.union(*(winners[k] for k in learned))
        teacher = winners['teacher']
        old = winners['epoch5']
        by_cap[str(cap)] = dict(any_of_nine_learned=len(union),epoch5=len(old),teacher=len(teacher),
            teacher_only_vs_epoch5=len(teacher-old),epoch5_only_vs_teacher=len(old-teacher),
            alternative_learned_rescues_vs_epoch5=len(union-old),
            teacher_success_outside_all_learned=len(teacher-union),
            any_learned_success_outside_teacher=len(union-teacher),
            no_learned_or_teacher_pickup=len(usable)-len(union|teacher))
    extra = {k:sum(1 for row in usable if (row['runs'][k]['pickup'] or 0)>96) for k in methods}
    return dict(usable=len(usable),caps=by_cap,extra_pickups_after_96=extra)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    with args.rows.open() as stream:
        rows=[json.loads(line) for line in stream]
    with args.out.open('x') as stream:
        json.dump(summarize(rows),stream,indent=2)
        stream.write('\n')
