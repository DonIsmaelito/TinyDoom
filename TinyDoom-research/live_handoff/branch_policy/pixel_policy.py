"""Pixel-only CNN and zero-argument CPU benchmark factory."""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn


class PixelPolicy(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(12, 24, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(64 * 4 * 4, 96), nn.ReLU(), nn.Linear(96, 3),
        )

    @staticmethod
    def pixels(history):
        return history.permute(0, 1, 4, 2, 3).flatten(1, 2).float().mul_(1 / 255)


def callback(model):
    @torch.inference_mode()
    def act(history):
        if history.shape != (4, 64, 64, 3) or history.dtype != np.uint8:
            raise ValueError('Expected oldest-first uint8[4,64,64,3]')
        logits = model(PixelPolicy.pixels(torch.from_numpy(history)[None]))
        return int(logits.argmax(dim=1).item())
    return act


def load_cpu(path):
    torch.set_num_threads(1)
    model = PixelPolicy()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()


@lru_cache(maxsize=1)
def _frozen_model(path):
    return load_cpu(path)


def make_policy():
    default = Path(__file__).resolve().parents[2] / 'results/live-policy-e185e43/selected.pt'
    return callback(_frozen_model(Path(os.environ.get('TINYDOOM_POLICY_CHECKPOINT', default)).resolve()))
