"""Matched outcome models and the archived CPU clearance baseline."""
import numpy as np
import torch
from torch import nn

from inputs import SEEDS


class OutcomeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(12, 24, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(1024, 128), nn.ReLU())
        self.travel = nn.Linear(128, 3)
        self.pickup = nn.Linear(128, 3)
        self.rays = nn.Linear(128, 13)

    def forward(self, images):
        state = self.encoder(images.float() / 255)
        return self.travel(state), self.pickup(state), self.rays(state).sigmoid()


def objective(outputs, travel, pickup, rays, auxiliary):
    predicted, logits, walls = outputs
    valid = travel.isfinite()
    target = travel.nan_to_num() / 192
    errors = nn.functional.smooth_l1_loss(predicted, target, reduction='none', beta=.1)
    loss = (valid * errors).sum() / valid.sum().clamp_min(1)
    loss = loss + nn.functional.binary_cross_entropy_with_logits(logits, pickup)
    if auxiliary:
        loss = loss + nn.functional.smooth_l1_loss(walls, rays, beta=.1)
    return loss


def distance_model():
    # Identical layer layout to the two archived 16x16 clearance encoders.
    return nn.Sequential(nn.Conv2d(3, 24, 3, padding=1, stride=2), nn.ReLU(),
                         nn.Conv2d(24, 32, 3, padding=1, stride=2), nn.ReLU(), nn.Flatten(),
                         nn.Linear(512, 96), nn.ReLU(), nn.Linear(96, 13), nn.Sigmoid())


@torch.no_grad()
def clearance_features(inputs, population):
    result = []
    for seed in SEEDS:
        model = distance_model().eval()
        model.load_state_dict(torch.load(inputs / f'clearance-{seed}.pt', map_location='cpu', weights_only=True))
        views = []
        for frames in population.images.split(64):
            latest = frames[:, -3:].float()
            thumb = nn.functional.avg_pool2d(latest, 4).round() / 255
            rays = model(thumb)
            views.append((rays[:, 7:] - rays[:, :6].flip((1,))).numpy())
        result.append(np.concatenate(views).astype(np.float64))
    return result


def fit_baseline(features, travel):
    delta = travel[:, 1] - travel[:, 2]
    valid = np.isfinite(delta)
    weights = []
    for x in features:
        train = x[valid]
        scale = np.maximum(np.sqrt(np.mean(train ** 2, axis=0)), 1e-9)
        norm = train / scale
        coeff = np.linalg.solve(norm.T @ norm + np.eye(norm.shape[1]), norm.T @ delta[valid])
        weights.append(coeff / scale)
    return np.stack(weights)


def baseline_delta(features, weights):
    return np.mean([x @ w for x, w in zip(features, weights, strict=True)], axis=0)
