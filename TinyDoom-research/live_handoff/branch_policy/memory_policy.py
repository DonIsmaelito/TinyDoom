"""Same RGB encoder and GRU for a four-frame window or a continuous history."""
from collections import deque

import torch
from torch import nn


class MemoryPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(64 * 4 * 4, 64), nn.ReLU(),
        )
        self.memory = nn.GRU(64, 64, batch_first=True)
        self.head = nn.Linear(64, 3)

    def encode(self, rgb):
        """Map [batch, time, 64, 64, 3] uint8 RGB to [batch, time, 64]."""
        batch, time = rgb.shape[:2]
        pixels = rgb.reshape(-1, 64, 64, 3).permute(0, 3, 1, 2).float() / 255
        return self.encoder(pixels).reshape(batch, time, -1)

    def forward(self, rgb, hidden=None):
        states, hidden = self.memory(self.encode(rgb), hidden)
        return self.head(states), hidden


class RGBStream:
    """Consume one observation per decision boundary, including spawn and idle."""
    def __init__(self, model, history):
        if history not in ('four', 'continuous'):
            raise ValueError('Expected four or continuous history')
        self.model = model
        self.history = history
        self.reset()

    def reset(self):
        self.hidden = None
        self.recent = deque(maxlen=4)

    @torch.inference_mode()
    def observe(self, rgb):
        if rgb.shape != (64, 64, 3) or rgb.dtype != torch.uint8:
            raise ValueError('Expected uint8[64,64,3] RGB')
        feature = self.model.encode(rgb[None, None])
        if self.history == 'continuous':
            states, self.hidden = self.model.memory(feature, self.hidden)
        else:
            self.recent.append(feature)
            states, _ = self.model.memory(torch.cat(tuple(self.recent), dim=1))
        return self.model.head(states[:, -1])[0]
