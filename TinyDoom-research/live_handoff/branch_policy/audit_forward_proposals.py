"""Audit the sealed epoch-5 policy without training or accessing confirmation."""
import asyncio
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from tqdm import tqdm

from pixel_policy import PixelPolicy, callback, load_cpu

ROOT = Path(__file__).resolve().parents[3]
CLONE = ROOT / 'TinyDoom-live-benchmark'
BENCH = CLONE / 'TinyDoom-research/live_handoff/benchmark'
RESULTS = ROOT / 'TinyDoom-research/results'
ARCHIVE = ROOT / 'agent2_context'
MODEL = RESULTS / 'live-policy-e185e43/selected.pt'
MANIFEST = RESULTS / 'live-policy-e185e43-corpus/ready.json'
OUT = RESULTS / 'live-policy-forward-audit-v1'
NAMES = ('forward', 'turn_left', 'turn_right')
REV = 'e185e43f3efd74424f5ba88aeb75225b09b16d67'
PLAN = tuple(zip(range(78500, 78512), product(('scripted', 'uniform'), (24, 96, 240), (0, 70)), strict=True))
sys.path.insert(0, str(BENCH))
from environment import BUTTONS, FIXTURE, MixedPolicy, action_buttons, load_manifest, replay
from record import record
from collect import BUTTONS as NATIVE_BUTTONS
import vizdoom as vzd


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def scores(model, histories):
    tensor = PixelPolicy.pixels(torch.from_numpy(histories))
    logits = model(tensor).numpy()
    if not np.isfinite(logits).all():
        raise ValueError('Nonfinite policy logits')
    return logits


def verify(model, observe):
    audit = read(RESULTS / 'live-policy-e185e43/cpu-benchmark-audit.json')
    paths = [MODEL, Path(__file__).with_name('pixel_policy.py'), Path(__file__).with_name('train_pixel_policy.py')]
    assert all(digest(p) == audit['artifacts_sha256'][str(p.relative_to(ROOT))] for p in paths)
    assert digest(MANIFEST) == '49c46c9d82c5b4a29f7fefae2c95ffeb4f8ebfb8673632b7535d40de8b948001'
    assert subprocess.check_output(['git', '-C', str(CLONE), 'rev-parse', 'HEAD'], text=True).strip() == REV
    subprocess.run(['git', '-C', str(CLONE), 'diff', '--exit-code', 'HEAD'], check=True)
    assert tuple(NATIVE_BUTTONS) == (vzd.Button.MOVE_FORWARD, vzd.Button.TURN_LEFT, vzd.Button.TURN_RIGHT)
    assert tuple(action_buttons(i) for i in range(3)) == BUTTONS
    with np.load(MANIFEST.parent / read(MANIFEST)['episodes']['train'][0]['path'], allow_pickle=False) as episode:
        history = episode['frames'][:4]
    reference = np.stack([history[t, :, :, c] for t in range(4) for c in range(3)]).astype(np.float32)
    np.testing.assert_allclose(PixelPolicy.pixels(torch.from_numpy(history)[None])[0].numpy(), reference / 255, rtol=0, atol=6e-8)
    assert observe(history) == int(scores(model, history[None])[0].argmax())
    assert digest(FIXTURE) == read(ARCHIVE / 'development-probes.json')['manifest_sha256']
    assert digest(MODEL) == read(ARCHIVE / 'development-probes.json')['checkpoint_sha256']


def corpus_scores(model, split):
    labels, values = [], []
    for row in tqdm(read(MANIFEST)['episodes'][split], desc=f'Teacher {split}'):
        path = MANIFEST.parent / row['path']
        assert digest(path) == row['sha256']
        with np.load(path, allow_pickle=False) as episode:
            frames, actions, mask = (episode[k] for k in ('frames', 'actions', 'expert_mask'))
        ix = np.maximum(np.flatnonzero(mask)[:, None] + np.arange(-3, 1), 0)
        labels.extend(actions[mask].tolist())
        if len(ix):
            values.extend(scores(model, frames[ix]).tolist())
    return np.array(labels), np.array(values)


def summarize(group, logits, label=None):
    best = logits.argmax(axis=1)
    margin = logits[:, 0] - logits[:, 1:].max(axis=1)
    return dict(group=group, decisions=len(best), forward=int((best==0).sum()), left=int((best==1).sum()),
                right=int((best==2).sum()), median_forward_margin=float(np.median(margin)),
                teacher_forward=int((label==0).sum()) if label is not None else -1,
                teacher_left=int((label==1).sum()) if label is not None else -1,
                teacher_right=int((label==2).sum()) if label is not None else -1)


def rollout(model, observe, row, directory, driver):
    script = MixedPolicy(np.random.default_rng(row['seed'] + 100000))
    applied, histories, logits = [], {}, []
    with replay(row, directory) as game:
        for t in range(96):
            history = game.history()
            value = scores(model, history[None])[0]
            action = script.next_action() if driver == 'scripted' else observe(history)
            assert driver == 'scripted' or action == int(value.argmax())
            if t in (0, 16, 32, 48, 64, 80):
                histories[t] = history
            logits.append(value.tolist())
            applied.append(action)
            game.step(action)
            if game.end:
                break
            if driver == 'scripted' and game.motion == 'wall_blocked':
                script.blocked()
        goal = game.goal_tic is not None
    forks = []
    for t, history in histories.items():
        with replay(row, directory) as game:
            for action in applied[:t]:
                game.step(action)
            np.testing.assert_array_equal(game.history(), history)
            game.step(0)
            outcome = game.end or game.motion
            forks.append(dict(decision=t, forward_outcome=outcome, logits=logits[t],
                              history_sha256=sha256(history.tobytes()).hexdigest()))
    return dict(seed=row['seed'], driver=driver, logits=logits, applied=applied, goal=goal, forks=forks)


async def main():
    model = load_cpu(MODEL)
    observe = callback(model)
    verify(model, observe)
    fixture_dir = OUT / 'fresh-fixtures'
    fixture_dir.mkdir(parents=True, exist_ok=False)
    records = []
    for split in ('train', 'dev'):
        labels, logits = corpus_scores(model, split)
        records.append(summarize(f'teacher_{split}_all', logits, labels))
        records.append(summarize(f'teacher_{split}_forward', logits[labels==0], labels[labels==0]))
    supplied = read(ARCHIVE / 'development-probes.json')['anchors']
    trace = [rollout(model, observe, row, FIXTURE.parent, 'scripted')
             for row in tqdm(load_manifest(FIXTURE)['anchors'], desc='Reproduce laptop probe') if row['status']=='usable']
    for original, actual in zip(supplied, trace, strict=True):
        counts = np.bincount(np.asarray(actual['logits']).argmax(axis=1), minlength=3)
        expected = [original['scripted_shadow']['proposals'].get(name,0) for name in NAMES]
        assert original['seed']==actual['seed'] and counts.tolist()==expected, (actual['seed'], counts, expected)
    rows = [record(fixture_dir, seed, *cell) for seed, cell in tqdm(PLAN, desc='Fresh probe fixtures')]
    assert not any(row['status']=='replay_mismatch' for row in rows)
    visits = [rollout(model, observe, row, fixture_dir, driver)
              for row in tqdm(rows, desc='Fresh paired drivers') if row['status']=='usable'
              for driver in ('scripted', 'epoch5')]
    for driver in ('scripted', 'epoch5'):
        subset = [r for r in visits if r['driver']==driver]
        records.append(summarize(f'fresh_{driver}_all', np.array([v for r in subset for v in r['logits']])))
        for name, outcomes in [('can_move', {'forward', 'goal'}), ('blocked', {'wall_blocked'})]:
            logits = [f['logits'] for r in subset for f in r['forks'] if f['forward_outcome'] in outcomes]
            if logits:
                records.append(summarize(f'fresh_{driver}_{name}', np.array(logits)))
    payload = dict(checkpoint_sha256=digest(MODEL), corpus_sha256=digest(MANIFEST), benchmark=REV,
                   schedule=PLAN, fixtures=rows, supplied_exact=True, supplied_replay=trace, fresh=visits, summary=records)
    (OUT / 'audit.json').write_text(json.dumps(payload, indent=2) + '\n')
    assert read(OUT / 'audit.json')['summary']==records
    print(json.dumps(records, indent=2), flush=True)
    import qualia
    table = qualia.table('tinydoom-forward-proposal-audit-v1', title='Forward proposals by state source and feasibility')
    print(await table.write(records, row_ids=[r['group'] for r in records]), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
