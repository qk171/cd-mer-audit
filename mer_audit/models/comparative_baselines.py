"""Shared phase-wise classifiers for the 112-pixel continuous-flow comparators."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _phases(x):
    if x.ndim != 5 or tuple(x.shape[1:]) != (2, 3, 112, 112) or x.dtype != torch.float32:
        raise ValueError(f'Expected float32 (B, 2, 3, 112, 112), got {tuple(x.shape)} ({x.dtype})')
    return x.flatten(0, 1)


class ResNet18Flow(nn.Module):
    """Shared ResNet-18, mean of two phase logits; paper runs used ImageNet-1K V1 weights."""

    def __init__(self, num_classes: int = 3, pretrained: bool = False):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        self.phase_net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.phase_net.fc = nn.Linear(self.phase_net.fc.in_features, num_classes)

    def forward(self, x):
        return self.phase_net(_phases(x)).reshape(x.shape[0], 2, -1).mean(dim=1)


class _ShallowPhase(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.streams = nn.ModuleList(
            nn.Sequential(nn.Conv2d(3, width, 3, padding=2), nn.ReLU(), nn.BatchNorm2d(width),
                          nn.MaxPool2d(3, stride=3, padding=1), nn.Dropout(0.5))
            for width in (3, 5, 8)
        )
        self.fc = nn.Linear(16 * 5 * 5, num_classes)

    def forward(self, x):
        x = F.interpolate(x, size=(28, 28), mode='area')
        combined = torch.cat([stream(x) for stream in self.streams], dim=1)
        return self.fc(F.avg_pool2d(combined, 2).flatten(1))


class Shallow3SFlow(nn.Module):
    """Apply one 1,683-parameter phase network to each flow field and average logits."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.phase_net = _ShallowPhase(num_classes)

    def forward(self, x):
        return self.phase_net(_phases(x)).reshape(x.shape[0], 2, -1).mean(dim=1)
