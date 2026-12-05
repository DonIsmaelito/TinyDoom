"""Verify the external research inputs and read one declared seed population."""
import hashlib
import io
import json
import sqlite3
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ARMS = ('continue', 'left', 'right')
SEEDS = (17, 29)
DIGESTS = {
    'forks.sqlite3': '23a2cf4ec60dd9ac2b13aea45d49eee0cfe1ea1d1eb0f9450be380610abe7b9e',
    'clearance-17.pt': 'fbb2e6825a47f2bf9253fb820aa3b6d40c88f489462940568a429031643b1f28',
    'clearance-29.pt': '16b2d8578ff1e99c84f58f9ec3f7acce7a48a8ebd359f96398d1ea1c63a3556c',
}
COUNTS = {'train': 2237, 'validation_a': 560, 'validation_b': 561}


def verify(directory):
    for name, expected in DIGESTS.items():
        with (directory / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'Input checksum mismatch for {name}')


def unpack(archive, directory):
    directory = directory.resolve()
    if directory.exists():
        verify(directory)
        return
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        staged = Path(tmp) / 'inputs'
        staged.mkdir()
        with zipfile.ZipFile(archive) as bundle:
            for name in DIGESTS:
                (staged / name).write_bytes(bundle.read(name))
        verify(staged)
        staged.rename(directory)


@dataclass
class Population:
    seeds: np.ndarray
    images: torch.Tensor
    travel: torch.Tensor
    pickup: torch.Tensor
    rays: torch.Tensor
    stops: np.ndarray
    scheduled: int


def population(directory, split, limit=None):
    db = (directory / 'forks.sqlite3').resolve()
    seeds, images, travel, pickup, rays = [], [], [], [], []
    stops = []
    query = ('SELECT seed, labels, rgb_png FROM starts WHERE split=? AND rgb_png IS NOT NULL '
             'ORDER BY seed LIMIT ?')
    with sqlite3.connect(db.as_uri() + '?mode=ro', uri=True) as con:
        scheduled = limit or con.execute("SELECT count(*) FROM starts WHERE split=?", (split,)).fetchone()[0]
        for seed, text, png in con.execute(query, (split, limit if limit else -1)):
            row = json.loads(text)
            with Image.open(io.BytesIO(png)) as img:
                frames = np.asarray(img).reshape(4, 64, 64, 3)
            if hashlib.sha256(frames.tobytes()).hexdigest() != row['anchor']['rgb_sha']:
                raise ValueError(f'Invalid RGB hash for {seed}')
            seeds.append(seed)
            images.append(frames.transpose(0, 3, 1, 2).reshape(12, 64, 64))
            travel.append([row['arms'][a]['travel'] for a in ARMS])
            pickup.append([row['arms'][a]['pickup'] for a in ARMS])
            rays.append(row['wall_rays'])
            stops.append([row['arms'][a]['stop'] for a in ARMS])
    if len(seeds) != (limit or COUNTS[split]):
        raise ValueError(f'Unexpected {split} population size: {len(seeds)}')
    return Population(np.array(seeds), torch.from_numpy(np.stack(images)),
                      torch.from_numpy(np.array(travel, dtype=np.float32)),
                      torch.tensor(pickup, dtype=torch.float32),
                      torch.tensor(rays, dtype=torch.float32) / 192, np.array(stops), scheduled)
