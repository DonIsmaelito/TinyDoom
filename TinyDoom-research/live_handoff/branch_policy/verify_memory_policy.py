"""Check streaming and training-interface parity on fixed replay fixtures, without training."""
import argparse
import asyncio
import json
import os
import tempfile

import numpy as np
import qualia
import torch
from tqdm import tqdm

from benchmark_native_deadline import OUT, replay
from environment import IDLE, Round
from memory_policy import MemoryPolicy, RGBStream

SEEDS = (78809, 78828, 78857, 78822)


def replay_stream(episode):
    row = episode['fixture']
    with replay(row, OUT / 'fixtures') as anchor:
        expected = anchor.history()
        expected_labels = anchor.labels()
    with Round(row['seed']) as game:
        frames = [game.frames[-1].copy()]
        for index, buttons in enumerate(row['prefix'], 1):
            assert index <= row['release_index'] or tuple(buttons) == IDLE
            game.advance(buttons)
            assert not game.end
            frames.append(game.frames[-1].copy())
        assert game.labels() == expected_labels
        np.testing.assert_array_equal(np.stack(frames[-4:]), expected)
        takeover = len(frames) - 1
        trace = episode['runs']['epoch5']
        for action, end_tic in zip(trace['actions'], trace['action_end_tics_from_takeover'], strict=True):
            game.step(action)
            assert game.tic - expected_labels['episode_tic'] == end_tic
            if not game.end:
                frames.append(game.frames[-1].copy())
        assert game.end == trace['native_outcome'] and game.goal_tic == trace['first_pickup_tic']
    return torch.from_numpy(np.stack(frames)), takeover


@torch.inference_mode()
def verify_case(episode, model, streams):
    rgb, takeover = replay_stream(episode)
    outputs = {}
    for name, stream in streams.items():
        stream.reset()
        outputs[name] = torch.stack([stream.observe(frame) for frame in rgb])
    batch_full, _ = model(rgb.unsqueeze(0))
    windows = rgb.unfold(0, 4, 1).movedim(-1, 1)
    batch_four, _ = model(windows)
    torch.testing.assert_close(outputs['continuous'], batch_full[0], atol=2e-6, rtol=0)
    torch.testing.assert_close(outputs['four'][3:], batch_four[:, -1], atol=2e-6, rtol=0)
    for name, stream in streams.items():
        stream.reset()
        torch.testing.assert_close(stream.observe(rgb[0]), outputs[name][0], atol=2e-6, rtol=0)
    cut, hidden = model(rgb[:takeover + 1].unsqueeze(0))
    torch.testing.assert_close(cut[0, -1], outputs['continuous'][takeover], atol=2e-6, rtol=0)
    if takeover + 1 < len(rgb):
        rest, _ = model(rgb[takeover + 1:].unsqueeze(0), hidden)
        torch.testing.assert_close(rest[0], outputs['continuous'][takeover + 1:], atol=2e-6, rtol=0)
    row = episode['fixture']
    return dict(seed=row['seed'], idle_decisions=row['idle_decisions'], remaining_tics=row['anchor']['remaining_tics'],
                observations=len(rgb), prefix_decisions=takeover, parameters=sum(p.numel() for p in model.parameters()),
                continuous_max_abs_logit_diff=float((outputs['continuous'] - batch_full[0]).abs().max()),
                four_max_abs_logit_diff=float((outputs['four'][3:] - batch_four[:, -1]).abs().max()),
                anchor_rgb_exact=True, native_trace_exact=True, round_reset_passed=True, chunk_carry_passed=True)


async def main(publish):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = MemoryPolicy().train(False)
    streams = {name: RGBStream(model, name) for name in ('four', 'continuous')}
    data = json.loads((OUT / 'results.json').read_text())
    by_seed = {episode['fixture']['seed']: episode for episode in data['episodes']}
    initial_directory = os.getcwd()
    with tempfile.TemporaryDirectory(prefix='tinydoom-memory-') as workdir:
        os.chdir(workdir)
        try:
            records = [verify_case(by_seed[seed], model, streams) for seed in tqdm(SEEDS, desc='CPU replay parity')]
        finally:
            os.chdir(initial_directory)
    print(json.dumps(records, indent=2), flush=True)
    if publish:
        table = qualia.table('tinydoom-memory-stream-check-v1', title='CPU RGB memory parity on fixed replays')
        print(await table.write(records, row_ids=[str(row['seed']) for row in records]), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record-evidence', action='store_true')
    args = parser.parse_args()
    asyncio.run(main(args.record_evidence))
