"""Verify a shared chronological update plan, without applying optimizer steps."""
import asyncio
from dataclasses import dataclass
import json

import numpy as np
import qualia
import torch
from torch.nn import functional as F
from tqdm import tqdm

from smoke_memory_training import DEFAULT, MemoryPolicy, hash_bytes, hash_file


@dataclass(frozen=True)
class Chunk:
    start: int
    stop: int
    target_start: int
    update: int | None


def chunk_plan(length, takeover, chunk_size, first_update):
    """Fixed boundaries in observation time; only post-takeover targets advance updates."""
    update = first_update
    for start in range(0, length, chunk_size):
        stop = min(start + chunk_size, length)
        labeled_start = min(stop, max(start, takeover))
        if labeled_start < stop:
            update += 1
            yield Chunk(start, stop, labeled_start, update)
        else:
            yield Chunk(start, stop, stop, None)


def checkpoint_due(update, final_update):
    return update is not None and update == final_update


def read_episodes():
    freeze = json.loads((DEFAULT/'freeze.json').read_text())
    collection = json.loads((DEFAULT/'collection.json').read_text())
    train_ids = {row[0] for row in freeze['training_schedule']}
    dev_ids = {row[0] for row in freeze['development_schedule']}
    assert not train_ids & dev_ids and {row['seed'] for row in collection} <= train_ids
    update = 0
    for row in collection:
        path = DEFAULT/row['path']
        assert hash_file(path) == row['sha256']
        with np.load(path, allow_pickle=False) as saved:
            rgb, target = (torch.from_numpy(saved[key]) for key in ('rgb', 'target'))
            takeover = int(saved['takeover'])
        assert len(rgb) == takeover + len(target) and takeover >= 3
        plan = tuple(chunk_plan(len(rgb), takeover, 32, update))
        update = plan[-1].update
        yield row['seed'], rgb, target, takeover, plan


@torch.inference_mode()
def dry_run(episodes, arm):
    torch.manual_seed(0)
    model = MemoryPolicy().train(False)
    payload = []
    updates, saved_updates = [], []
    context_frames = 0
    total_loss = 0.0
    final_update = episodes[-1][-1][-1].update
    for seed, rgb, targets, takeover, plan in tqdm(episodes, desc=f'Dry run: {arm}'):
        state = None  # The new episode owns its own state.
        masks = []
        captured = []
        for chunk in plan:
            a, b, t = chunk.start, chunk.stop, chunk.target_start
            context_frames += t - a
            masks.extend(range(t, b))
            if arm == 'continuous':
                sequence_logits, state = model(rgb[a:b].unsqueeze(0), state)
                logits = sequence_logits[0, t-a:]
            elif t < b:
                windows = rgb[t-3:b].unfold(0, 4, 1).movedim(-1, 1)
                sequence_logits, _ = model(windows)
                logits = sequence_logits[:, -1]
            if chunk.update is None:
                assert t == b
                continue
            labels = targets[t-takeover:b-takeover]
            assert logits.shape == (len(labels), 3) and len(labels) > 0
            total_loss += float(F.cross_entropy(logits, labels, reduction='sum'))
            captured.append(logits)
            payload.extend((seed, index, int(label)) for index, label in zip(range(t, b), labels, strict=True))
            updates.append(chunk.update)
            if checkpoint_due(chunk.update, final_update):
                saved_updates.append(chunk.update)
        assert masks == list(range(takeover, len(rgb)))
        if arm == 'continuous':
            reference, _ = model(rgb.unsqueeze(0))
            torch.testing.assert_close(torch.cat(captured), reference[0, takeover:], atol=2e-6, rtol=0)
    assert updates == list(range(1, final_update + 1)) and saved_updates == [final_update]
    assert np.isfinite(total_loss)
    return dict(arm=arm, episodes=len(episodes), labels=len(payload), masked_prefix_frames=context_frames,
                planned_updates=len(updates), checkpoint_update=saved_updates[0],
                target_schedule_sha256=hash_bytes(json.dumps(payload).encode()),
                optimizer_steps=0)


async def main():
    torch.set_num_threads(1)
    episodes = tuple(read_episodes())
    rows = [dry_run(episodes, arm) for arm in ('four', 'continuous')]
    assert rows[0]['target_schedule_sha256'] == rows[1]['target_schedule_sha256']
    print(json.dumps(rows, indent=2), flush=True)
    table = qualia.table('tinydoom-memory-chunk-dry-run-v1', title='Matched memory chunk and loss-mask dry run')
    print(await table.write(rows, row_ids=[row['arm'] for row in rows]), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
