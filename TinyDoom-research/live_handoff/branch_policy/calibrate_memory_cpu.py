"""Time a short matched chronological training workload; discard all weights."""
import asyncio
import json
from time import perf_counter

import numpy as np
import qualia
import torch
from torch.nn import functional as F
from tqdm import tqdm

from collect_memory_corpus import CORPUS
from dry_run_memory_harness import chunk_plan
from smoke_memory_training import MemoryPolicy, hash_bytes, hash_file, write_json

CHUNK = 32
CALIBRATION_EPISODES = 12
WARMUP_EPISODES = 2


def load_examples(rows):
    examples = []
    for row in rows:
        path = CORPUS/row['path']
        assert hash_file(path) == row['sha256']
        with np.load(path, allow_pickle=False) as archive:
            rgb, labels = (torch.from_numpy(archive[key]) for key in ('rgb', 'target'))
            takeover = int(archive['takeover'])
        assert len(rgb) == takeover + len(labels)
        examples.append((row['seed'], rgb, labels, takeover))
    return examples


def step_logits(model, rgb, a, b, t, state, arm):
    if arm == 'continuous':
        logits, state = model(rgb[a:b].unsqueeze(0), state)
        return logits[0, t-a:], state.detach()
    # Encode shared frames once per update, preserving gradients through their reuse.
    encoded = model.encode(rgb[t-3:b].unsqueeze(0))[0]
    windows = encoded.unfold(0, 4, 1).movedim(-1, 1).contiguous()
    states, _ = model.memory(windows)
    return model.head(states[:, -1]), None


@torch.no_grad()
def check_window_equivalence(example):
    _, rgb, labels, start = example
    count = min(len(labels), CHUNK)
    model = MemoryPolicy()
    cached, _ = step_logits(model, rgb, start, start+count, start, None, 'four')
    materialized = rgb[start-3:start+count].unfold(0, 4, 1).movedim(-1, 1)
    baseline, _ = model(materialized)
    torch.testing.assert_close(cached, baseline[:, -1], atol=2e-6, rtol=0)


def run_arm(examples, arm):
    torch.manual_seed(0)
    model = MemoryPolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    times, target_ids = [], []
    measured_updates = 0
    for index, (seed, rgb, labels, takeover) in enumerate(tqdm(examples, desc=f'CPU timing: {arm}')):
        started = perf_counter()
        state = None
        for block in chunk_plan(len(rgb), takeover, CHUNK, 0):
            a, b, t = block.start, block.stop, block.target_start
            if block.update is None:
                if arm == 'continuous':
                    with torch.no_grad():
                        _, state = model(rgb[a:b].unsqueeze(0), state)
                continue
            optimizer.zero_grad(set_to_none=True)
            logits, state = step_logits(model, rgb, a, b, t, state, arm)
            targets = labels[t-takeover:b-takeover]
            loss = F.cross_entropy(logits, targets)
            assert torch.isfinite(loss)
            loss.backward()
            for parameter in model.parameters():
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            optimizer.step()
            if index >= WARMUP_EPISODES:
                measured_updates += 1
                target_ids.extend((seed, frame, int(label)) for frame, label in zip(range(t, b), targets, strict=True))
        elapsed = perf_counter() - started
        if index >= WARMUP_EPISODES:
            times.append(elapsed)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    seconds = sum(times)
    return dict(arm=arm, chunk=CHUNK, cpu_threads=torch.get_num_threads(), warmup_episodes=WARMUP_EPISODES,
                timed_episodes=len(times), updates=measured_updates, labels=len(target_ids), seconds=seconds,
                labels_per_second=len(target_ids)/seconds, updates_per_second=measured_updates/seconds,
                median_episode_seconds=float(np.median(times)),
                target_schedule_sha256=hash_bytes(json.dumps(target_ids).encode()))


async def main():
    torch.set_num_threads(1)
    corpus = json.loads((CORPUS/'collection.json').read_text())
    usable = [row for row in corpus if row['status'] == 'usable']
    indices = np.linspace(0, len(usable)-1, CALIBRATION_EPISODES+WARMUP_EPISODES, dtype=int)
    assert len(set(indices)) == len(indices)
    selected = [usable[i] for i in indices]
    started = perf_counter()
    examples = load_examples(selected)
    input_seconds = perf_counter() - started
    check_window_equivalence(examples[0])
    rows = [run_arm(examples, arm) for arm in ('four', 'continuous')]
    assert rows[0]['target_schedule_sha256'] == rows[1]['target_schedule_sha256']
    assert rows[0]['updates'] == rows[1]['updates']
    sweep_updates = sum((row['prefix_frames'] + row['teacher_labels'] - 1) // CHUNK
                        - row['prefix_frames'] // CHUNK + 1 for row in usable)
    sweep_labels = sum(row['teacher_labels'] for row in usable)
    for row in rows:
        row.update(corpus_sweep_updates=sweep_updates, corpus_sweep_labels=sweep_labels,
                   projected_sweep_seconds=sweep_updates / row['updates_per_second'])
    write_json(CORPUS/'cpu-calibration.json', dict(training_seeds=[row['seed'] for row in selected],
                                                  archive_load_seconds=input_seconds, rows=rows))
    print(json.dumps(dict(archive_load_seconds=input_seconds, rows=rows), indent=2), flush=True)
    table = qualia.table('tinydoom-memory-cpu-calibration-v1', title='CPU throughput for matched memory arms')
    print(await table.write(rows, row_ids=[row['arm'] for row in rows]), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
