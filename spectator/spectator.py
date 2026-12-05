"""Watch the frozen pixel policy play a disposable headless My Way Home round."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic

import numpy as np
from PIL import Image
import torch
import vizdoom

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent / 'TinyDoom-research'
sys.path.insert(0, str(RESEARCH / 'live_handoff/benchmark'))
sys.path.insert(0, str(RESEARCH / 'live_handoff/branch_policy'))
from environment import Round
from memory_policy import MemoryPolicy, RGBStream

CHECKPOINT = RESEARCH / 'results/live-policy-supervision-paired-v1/learner-0-final.pt'
EXPECTED = 'db3310f00ef6c7f7f0978cee1bb0e3ad9d3e2b58e23ef6cb5191a8b66d70501b'
FIRST = 617000
BUTTONS = ('Forward', 'Turn left', 'Turn right')


def load_player():
    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError('Unexpected model checkpoint')
    torch.set_num_threads(1)
    model = MemoryPolicy().eval()
    model.load_state_dict(torch.load(CHECKPOINT, map_location='cpu', weights_only=True))
    return model


class Attempt:
    def __init__(self, model, seed):
        self.seed = seed
        self.env = Round(seed)
        self.player = RGBStream(model, 'four')
        spawn = torch.from_numpy(self.env.frames[-1].copy())
        for _ in range(3):
            self.player.observe(spawn)
        self.actions = bytearray()
        self.start = self.env.start_tic
        self.armor_start = int(self.env.game.get_game_variable(vizdoom.GameVariable.ARMOR))
        if self.armor_start:
            raise ValueError('Armor already present at spawn')
        self.image = self.view()

    def view(self):
        return np.ascontiguousarray(self.env.game.get_state().screen_buffer).copy()

    @property
    def finished(self):
        return self.env.goal_tic is not None or bool(self.env.end)

    def step(self):
        frame = torch.from_numpy(self.env.frames[-1].copy())
        action = int(self.player.observe(frame).argmax())
        self.actions.append(action)
        self.env.step(action)
        if not self.env.end:
            self.image = self.view()
        return BUTTONS[action]

    def result(self):
        return dict(seed=self.seed, decisions=len(self.actions), tics=self.env.tics_played,
                    pickup_tic_after_spawn=None if self.env.goal_tic is None else self.env.goal_tic-self.start,
                    armor_at_spawn=self.armor_start, armor_at_stop=int(self.env.game.get_game_variable(vizdoom.GameVariable.ARMOR)),
                    result='armor pickup' if self.env.goal_tic is not None else self.env.end,
                    action_trace_sha256=hashlib.sha256(self.actions).hexdigest())

    def close(self):
        self.env.game.close()


def run(model, seed):
    r = Attempt(model, seed)
    try:
        while not r.finished:
            r.step()
        return r.result()
    finally:
        r.close()


def verify(model):
    trials = []
    for seed in range(FIRST, FIRST+8):
        result = run(model,seed)
        trials.append(result)
        print(result,flush=True)
        if result['result']=='armor pickup':
            break
    sample = trials[-1]
    replay = run(model, sample['seed'])
    proof = json.loads((HERE/'replay.json').read_text())
    if trials != proof['runs'] or replay != proof['independent_replay']:
        raise ValueError('The replay differs from the published engine trace')
    print('Verified checkpoint, pickup and action trace.')



def show(model):
    import tkinter as tk
    from tkinter import ttk
    from PIL import ImageTk
    proof=json.loads((HERE/'replay.json').read_text())
    sample=proof['independent_replay']
    root=tk.Tk()
    root.title('TinyDoom spectator · My Way Home')
    box=ttk.Frame(root,padding=14)
    box.pack()
    ttk.Label(box,text='My Way Home   /   Learner-0 pixel policy',font=('Helvetica',18,'bold')).pack(anchor='w')
    screen=ttk.Label(box)
    screen.pack(pady=8)
    status=tk.StringVar()
    ttk.Label(box,textvariable=status).pack(anchor='w')
    bar=ttk.Frame(box)
    bar.pack(anchor='w',pady=9)
    session=None
    timer=None
    seed=sample['seed']

    def draw():
        screen.image=ImageTk.PhotoImage(Image.fromarray(session.image).resize((640,480),Image.Resampling.NEAREST))
        screen.configure(image=screen.image)

    def reset(s):
        nonlocal session,timer,seed
        if timer is not None:
            root.after_cancel(timer)
            timer=None
        if session:
            session.close()
        seed=s
        session=Attempt(model,s)
        draw()

    def tick():
        nonlocal timer
        timer=None
        begin=monotonic()
        label=session.step()
        draw()
        status.set(f'Seed {seed}   ·   Decision {len(session.actions)}   ·   {label}')
        if session.finished:
            result=session.result()
            extra='   ·   Verified replay match' if seed==sample['seed'] and result==sample else ''
            status.set(f"{result['result'].upper()}   ·   Seed {seed}   ·   {len(session.actions)} decisions"+extra)
        else:
            timer=root.after(max(1,round(1000*(4/35-(monotonic()-begin)))),tick)

    def start(s):
        reset(s)
        tick()

    def close():
        if timer is not None:
            root.after_cancel(timer)
        if session:
            session.close()
        root.destroy()

    ttk.Button(bar,text='Watch verified run',command=lambda:start(sample['seed'])).pack(side='left')
    ttk.Button(bar,text='Try next seed',command=lambda:start(seed+1)).pack(side='left',padx=8)
    root.protocol('WM_DELETE_WINDOW',close)
    root.bind('<Escape>',lambda _:close())
    reset(seed)
    status.set(f'Ready at spawn   ·   Seed {seed}   ·   Click Watch verified run to start')
    root.lift()
    root.attributes('-topmost',True)
    root.after(900,lambda:root.attributes('-topmost',False))
    root.update()
    print('Spectator window mapped:',root.winfo_ismapped(),flush=True)
    root.mainloop()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        os.chdir(scratch)
        model=load_player()
        (verify if args.verify else show)(model)
