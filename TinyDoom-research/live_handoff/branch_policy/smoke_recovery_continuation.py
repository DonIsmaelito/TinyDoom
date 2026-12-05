"""Verify preparation and exercise both real-data consumers without optimizer updates."""
import argparse
import asyncio
from pathlib import Path
from time import monotonic

import numpy as np
import qualia
import torch
from torch.nn.functional import cross_entropy

from pixel_policy import PixelPolicy, load_cpu
from probe_stall_recovery import CHECKPOINT, PINNED, hash_bytes, hash_file, write_json
from recovery_batches import BATCH, RECOVERY_SLOTS, SHARED, load_recovery, load_route, make_batch, matched_indices
from verify_recovery_continuation import verify


@torch.inference_mode()
def smoke(out):
    started = monotonic()
    route, recovery = load_route(), load_recovery(out)
    assert hash_file(CHECKPOINT) == PINNED[CHECKPOINT]
    model = load_cpu(CHECKPOINT)
    initial_hashes = {k: hash_bytes(v.numpy().tobytes()) for k, v in model.state_dict().items()}
    results = []
    for idx, (route_idx, rec_idx) in enumerate(matched_indices(len(route[-1]), len(recovery[-1]), steps=3)):
        assert len(set(route_idx)) == BATCH and len(set(rec_idx)) == RECOVERY_SLOTS
        control = make_batch(route, recovery, route_idx, rec_idx, mixed=False, device='cpu')
        mixed = make_batch(route, recovery, route_idx, rec_idx, mixed=True, device='cpu')
        for ctrl, treat in zip(control, mixed, strict=True):
            torch.testing.assert_close(ctrl[:SHARED], treat[:SHARED], rtol=0, atol=0)
        rgb, history, targets = route
        torch.testing.assert_close(control[0][SHARED:], PixelPolicy.pixels(torch.from_numpy(rgb[history[route_idx[SHARED:]]])), rtol=0, atol=0)
        torch.testing.assert_close(control[1][SHARED:], torch.from_numpy(targets[route_idx[SHARED:]]).long())
        torch.testing.assert_close(mixed[0][SHARED:], PixelPolicy.pixels(torch.from_numpy(recovery[0][rec_idx])), rtol=0, atol=0)
        torch.testing.assert_close(mixed[1][SHARED:], torch.from_numpy(recovery[1][rec_idx]).long())
        for arm, (pixels, labels) in [('route_only', control), ('with_recovery', mixed)]:
            logits = model(pixels)
            assert pixels.shape == (BATCH, 12, 64, 64) and logits.shape == (BATCH, 3)
            assert bool(torch.isfinite(logits).all()) and bool(((labels >= 0) & (labels < 3)).all())
            loss = float(cross_entropy(logits, labels))
            assert np.isfinite(loss)
            results.append(dict(batch=idx, arm=arm, cross_entropy=loss))
    assert initial_hashes == {k: hash_bytes(v.numpy().tobytes()) for k, v in model.state_dict().items()}
    audit = dict(smoke_pass=True, optimizer_updates=0, batches_per_arm=3, batch_size=BATCH,
                 shared_route_slots=SHARED, replacement_slots=RECOVERY_SLOTS,
                 route_labels=len(route[-1]), recovery_labels=len(recovery[-1]),
                 weights_unchanged=True, checkpoint_sha256=hash_file(CHECKPOINT),
                 verified_recovery_sha256=hash_file(out / 'verified-recovery.json'),
                 batch_source_sha256=hash_file(Path(__file__).with_name('recovery_batches.py')),
                 wall_seconds=monotonic() - started, batches=results)
    write_json(out / 'consumer-smoke.json', audit)
    assert hash_file(out / 'verified-recovery.json') == audit['verified_recovery_sha256']
    print(f"Consumer passed: {audit['route_labels']} route and {audit['recovery_labels']} recovery labels; weights unchanged", flush=True)


async def main(out, publish):
    audit, rows = verify(out, smoke=False)
    if publish:
        table = qualia.table('my-way-home-recovery-continuation-prep-v1', title='Verified recovery training label supply')
        receipt = await table.write(rows, row_ids=[f"seed-{row['seed']}" for row in rows])
        print('TABLE RECEIPT:', receipt, flush=True)
    if not audit['replay_gate']:
        raise SystemExit('Replay/label gate did not pass; no continuation authorized by this protocol')
    smoke(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--publish', action='store_true', help='Record fresh per-handoff evidence once')
    args = parser.parse_args()
    asyncio.run(main(args.output, args.publish))
