"""Collect fresh paired recovery traces, without touching evaluation seeds."""
import argparse
import json
import os
from pathlib import Path
from time import monotonic

from tqdm import tqdm

from probe_stall_recovery import (CELLS, CHECKPOINT, HERE, Maze, ReplayError,
                                  evaluate_episode, hash_bytes, hash_file, make_policy,
                                  privileged_game, provenance, record, summarize, vzd, write_json)


def schedule(start):
    return [(start + i, *cell) for i, cell in enumerate(CELLS * 2)]


COLLECTION = schedule(78200)
DEVELOPMENT = schedule(78300)
PROTOCOL = HERE / 'recovery-continuation-protocol.md'


def make_maze():
    scout = privileged_game(76000)
    try:
        scout.new_episode()
        return Maze(scout.get_state())
    finally:
        scout.close()


def collect(out, smoke):
    started = monotonic()
    plan = COLLECTION[:1] if smoke else COLLECTION
    meta = provenance(plan)
    meta.update(protocol_sha256=hash_file(PROTOCOL), collector_sha256=hash_file(Path(__file__)),
                reserved_development_schedule=DEVELOPMENT, smoke_only=smoke)
    os.environ['TINYDOOM_POLICY_CHECKPOINT'] = str(CHECKPOINT)
    make_policy()
    maze = make_maze()
    out.mkdir(parents=True, exist_ok=False)
    fixtures, labels_dir = out / 'fixtures', out / 'labels'
    fixtures.mkdir()
    labels_dir.mkdir()
    write_json(out / 'provenance.json', meta)
    rows, episodes, error = [], [], None
    with (out / 'episodes.jsonl').open('w') as log:
        for setup in tqdm(plan, desc='Collecting paired recovery traces'):
            if monotonic() - started > 420:
                error = 'Collection time budget exceeded'
                break
            row = record(fixtures, *setup)
            rows.append(row)
            try:
                episode = evaluate_episode(row, fixtures, labels_dir, maze)
            except ReplayError as exc:
                error = f'Seed {setup[0]}: {exc}'
                break
            episodes.append(episode)
            log.write(json.dumps(episode) + '\n')
            log.flush()
    raw = (json.dumps(dict(schema=1, vizdoom=vzd.__version__, anchors=rows), separators=(',', ':')) + '\n').encode()
    (fixtures / 'manifest.json').write_bytes(raw)
    (fixtures / 'manifest.sha256').write_text(f'{hash_bytes(raw)}  manifest.json\n')
    summary = summarize(episodes, monotonic() - started, len(plan), error)
    summary.pop('advance')  # Pilot-specific gate; continuation has a separate verified gate.
    write_json(out / 'collection-summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    if error:
        raise SystemExit(error)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    collect(args.output, args.smoke)
