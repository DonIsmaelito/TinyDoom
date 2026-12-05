"""Complete only the frozen training schedule, then audit every saved label archive."""
import argparse
import asyncio
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil

import numpy as np
import qualia
from tqdm import tqdm

from smoke_memory_training import DEFAULT, ROOT, Maze, collect, hash_file, privileged_game, provenance, write_json

CORPUS = DEFAULT.with_name('live-policy-memory-corpus-v1')
WORKER_MAZE = None


def init_worker(root, scout_seed):
    global WORKER_MAZE
    scratch = root/'workers'/str(os.getpid())
    scratch.mkdir(parents=True)
    os.chdir(scratch)
    scout = privileged_game(scout_seed)
    try:
        WORKER_MAZE = Maze(scout.get_state())
    finally:
        scout.close()


def collect_one(job):
    root, spec = job
    report, _ = collect(root, spec, WORKER_MAZE)
    return report


def copy_smoke_inputs(output):
    episodes = json.loads((DEFAULT/'collection.json').read_text())
    for episode in episodes:
        seed = episode['seed']
        for name in (f'fixtures/{seed}.json', f'fixtures/rgb-{seed}.png', episode['path']):
            shutil.copyfile(DEFAULT/name, output/name)
    return {episode['seed']: episode for episode in episodes}


def inspect_episode(output, spec, episode):
    seed, driver, release, idle = spec
    assert (episode['seed'], episode['driver'], episode['idle_decisions']) == (seed, driver, idle)
    fixture = json.loads((output/'fixtures'/f'{seed}.json').read_text())
    assert (fixture['seed'], fixture['driver'], fixture['planned_release_limit'], fixture['idle_decisions']) == tuple(spec)
    assert fixture['status'] == episode['status'] and fixture['status'] != 'replay_mismatch'
    episode['release'] = release
    if episode['status'] != 'usable':
        assert 'path' not in episode and episode['status'] in ('terminal_before_release', 'terminal_during_delay')
        return
    path = output/episode['path']
    assert hash_file(path) == episode['sha256']
    with np.load(path, allow_pickle=False) as item:
        rgb, targets, ticks = item['rgb'], item['target'], item['target_tic']
        takeover = int(item['takeover'])
        assert takeover == len(fixture['prefix']) == fixture['anchor']['decision_index']
        assert rgb.shape == (takeover + len(targets), 64, 64, 3) and rgb.dtype == np.uint8
        assert len(targets) == len(ticks) == episode['teacher_labels'] > 0 and np.isin(targets, [0, 1, 2]).all()
        assert ticks[0] == fixture['anchor']['episode_tic'] and (np.diff(ticks) == 4).all()
    episode['action_counts'] = np.bincount(targets, minlength=3).tolist()
    episode['prefix_frames'] = takeover
    episode['bytes'] = path.stat().st_size


def summarize(rows, driver, release, idle):
    status = Counter(row['status'] for row in rows)
    accepted = [row for row in rows if row['status'] == 'usable']
    counts = [sum(row['action_counts'][a] for row in accepted) for a in range(3)]
    assert sum(counts) == sum(row['teacher_labels'] for row in accepted)
    return dict(driver=driver, release=release, idle=idle, scheduled=len(rows), usable=len(accepted),
                terminal_before_release=status['terminal_before_release'], terminal_during_idle=status['terminal_during_delay'],
                successful_teacher=sum(row['pickup_tic'] is not None for row in accepted),
                labels=sum(counts), action_0=counts[0], action_1=counts[1], action_2=counts[2],
                pre_takeover_frames=sum(row['prefix_frames'] for row in accepted),
                archive_bytes=sum(row['bytes'] for row in accepted))


async def main(output, workers):
    freeze_path = DEFAULT/'freeze.json'
    frozen = json.loads(freeze_path.read_text())
    plan = frozen['training_schedule']
    train, dev = ({row[0] for row in frozen[key]} for key in ('training_schedule', 'development_schedule'))
    assert len(plan) == len(train) and not train & dev
    pinned = provenance(plan)['sha256']
    assert all(frozen['sha256'][key] == digest for key, digest in pinned.items())
    assert all(hash_file(ROOT/key) == digest for key, digest in frozen['sha256'].items() if key not in pinned)
    output.mkdir(parents=True, exist_ok=False)
    (output/'fixtures').mkdir()
    write_json(output/'collection-freeze.json', dict(source_freeze=str(freeze_path.relative_to(ROOT)),
                                                     source_sha256=hash_file(freeze_path),
                                                     collector_sha256=hash_file(Path(__file__)),
                                                     split='training', workers=workers, schedule=plan))
    previous = copy_smoke_inputs(output)
    jobs = [(output, spec) for spec in plan if spec[0] not in previous]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn'), initializer=init_worker,
                             initargs=(output, plan[0][0])) as pool:
        for result in tqdm(pool.map(collect_one, jobs, chunksize=1), total=len(jobs), desc='Frozen training replays'):
            previous[result['seed']] = result
    rows = [previous[spec[0]] for spec in plan]
    for spec, row in tqdm(list(zip(plan, rows, strict=True)), desc='Auditing frozen archives'):
        inspect_episode(output, spec, row)
    assert set(previous) == train
    cells = sorted({(row['driver'], row['release'], row['idle_decisions']) for row in rows})
    summary = [summarize(rows, 'all', -1, -1)]
    for driver, release, idle in cells:
        subset = [row for row in rows if (row['driver'], row['release'], row['idle_decisions']) == (driver, release, idle)]
        summary.append(summarize(subset, driver, release, idle))
    write_json(output/'collection.json', rows)
    write_json(output/'coverage.json', summary)
    print(json.dumps(summary[0], indent=2), flush=True)
    table = qualia.table('tinydoom-memory-corpus-coverage-v1', title='Frozen training corpus coverage by handoff cell')
    print(await table.write(summary, row_ids=[f"{r['driver']}:{r['release']}:{r['idle']}" for r in summary]), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=CORPUS)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    asyncio.run(main(args.output.resolve(), args.workers))
