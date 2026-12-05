"""Replay one recovered and one spoiled archived Doom round per validation block."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import torch

from inputs import verify
from models import OutcomeModel
from pixel_policy import callback, load_cpu
from probe_stall_recovery import CHECKPOINT, record, replay
from replay_selector import OPENINGS, SEEDS


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'controls', 'models', 'out'):
        p.add_argument('--'+name,type=Path,required=True)
    args = p.parse_args()
    verify(args.inputs)
    output = args.out.resolve()
    cases = json.loads(args.controls.read_text())
    old = callback(load_cpu(CHECKPOINT))
    ensemble = []
    for seed in SEEDS:
        net = OutcomeModel().eval()
        net.load_state_dict(torch.load(args.models/f'direct-{seed}.pt',map_location='cpu',weights_only=True))
        ensemble.append(net)
    db = (args.inputs/'forks.sqlite3').resolve()
    report = []
    with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as con, tempfile.TemporaryDirectory() as tmp:
        previous = Path.cwd()
        os.chdir(tmp)
        try:
            for split in ('validation_a','validation_b'):
                for example in ('first_rescue','first_regression'):
                    expected = cases[split]['direct'][example]
                    seed = expected['seed']
                    archived = json.loads(con.execute('SELECT labels FROM starts WHERE seed=? AND split=?',
                                                      (seed,split)).fetchone()[0])
                    row = record(Path(tmp),seed,archived['driver'],archived['release'],archived['idle'])
                    assert row['status']=='usable'
                    with replay(row,Path(tmp)) as game:
                        frames = game.history()
                        digest = hashlib.sha256(frames.tobytes()).hexdigest()
                        assert digest == archived['anchor']['rgb_sha']
                        x = torch.from_numpy(frames.transpose(0,3,1,2).reshape(1,12,64,64).copy())
                        choice = tuple(OPENINGS)[int(torch.stack([net(x)[1].sigmoid() for net in ensemble]).mean(0).argmax())]
                        assert choice == expected['choice']
                    outcomes = []
                    for arm,opening in OPENINGS.items():
                        actions = []
                        with replay(row,Path(tmp)) as game:
                            while not game.end and game.goal_tic is None and len(actions)<96:
                                step = len(actions)
                                action = opening[step] if step<len(opening) else old(game.history())
                                actions.append(action)
                                game.step(action)
                            outcomes.append(int(game.goal_tic is not None))
                        assert ''.join(map(str,actions)) == archived['arms'][arm]['actions'], (seed, arm, actions, archived['arms'][arm]['actions'])
                    assert outcomes == expected['outcomes']
                    report.append(dict(split=split,example=example,seed=seed,choice=choice,outcomes=outcomes,
                                       identical_anchor=True,identical_action_traces=3))
        finally:
            os.chdir(previous)
    with output.open('x') as out:
        json.dump(report,out,indent=2)
        out.write('\n')


if __name__=='__main__':
    main()
