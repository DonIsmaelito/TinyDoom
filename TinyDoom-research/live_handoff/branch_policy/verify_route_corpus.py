"""Verify a sealed TinyDoom demonstration manifest from the consumer side."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm


def sha256(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def verify(manifest_path):
    manifest = json.loads(manifest_path.read_text())
    assert manifest['status'] == 'ready' and manifest['schema_version'] == 1
    assert manifest['protocol']['actions'] == ['forward', 'left', 'right']
    assert manifest['protocol']['tics_per_decision'] == 4
    all_seeds, all_paths = set(), set()
    for split in ('train', 'dev'):
        rows = manifest['episodes'][split]
        summary, = [summary for summary in manifest['summaries'] if summary['split'] == split]
        assert len(rows) == summary['successful_episodes']
        lo, hi = manifest['protocol']['seed_schedule'][split]
        counts = np.zeros(3, dtype=np.int64)
        for row in tqdm(rows, desc=f'Checking {split} manifest entries'):
            assert row['replay_verified'] and row['success'] and not row['timeout']
            assert lo <= row['seed'] < hi and row['seed'] not in all_seeds
            all_seeds.add(row['seed'])
            assert row['path'] not in all_paths
            all_paths.add(row['path'])
            path = manifest_path.parent / row['path']
            assert path.parent == manifest_path.parent / split
            assert sha256(path) == row['sha256'], path
            with np.load(path, allow_pickle=False) as episode:
                frames, actions, expert = (episode[key] for key in ('frames', 'actions', 'expert_mask'))
                assert frames.shape == (len(actions), 64, 64, 3)
                assert frames.dtype == actions.dtype == np.uint8 and expert.dtype == bool
                assert len(actions) == len(expert) == row['decisions'] and expert.any()
                assert int(episode['seed']) == row['seed'] and bool(episode['success'])
                first_expert = int(np.flatnonzero(expert)[0])
                indices = np.maximum(np.arange(first_expert - 3, first_expert + 1), 0)
                context = frames[indices]
                assert context.shape == (4, 64, 64, 3) and np.array_equal(context[-1], frames[first_expert])
                if first_expert == 0:
                    assert np.array_equal(context, np.repeat(frames[:1], 4, axis=0))
                counts += np.bincount(actions[expert], minlength=3)
        assert counts.tolist() == summary['action_label_counts']
        assert int(counts.sum()) == summary['retained_decisions']
        print(f'{split}: verified {len(rows)} files and {int(counts.sum())} expert labels')
    print(f'Manifest SHA-256: {sha256(manifest_path)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    verify(parser.parse_args().manifest)
