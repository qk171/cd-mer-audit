"""
RefFlow-9F (89,811 parameters): Apex-free 9-frame onset-referenced continuous-flow baseline
with per-region additive temporal attention.

StepFlow-9F shares the exact same 89,811-parameter TemporalFlowNet architecture and differs
solely in receiving adjacent-step flow fields F(t_{k-1} -> t_k) rather than onset-referenced
cumulative fields F(t_0 -> t_k).
"""
from __future__ import annotations

import torch
from torch import nn

from .symflow_3f import anatomical_means, SymFlow3F

NUM_STEPS: int = 8


def _check_temporal_tensor(x: torch.Tensor) -> None:
    if x.ndim != 5 or tuple(x.shape[1:]) != (NUM_STEPS, 3, 112, 112) or x.dtype != torch.float32:
        raise ValueError(
            f"Expected float32 tensor of shape (B, 8, 3, 112, 112), got {tuple(x.shape)} ({x.dtype})"
        )


def apply_temporal_transform(
    x: torch.Tensor,
    sym112_mask: torch.Tensor,
    training: bool = False,
    flip_draw: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Apply bilaterally symmetric inner-face mask SYM112 across all 8 temporal steps, and
    one shared clip-level sign-consistent horizontal mirror (sigma = [-1, +1, +1]) during training.
    """
    _check_temporal_tensor(x)
    mask = torch.as_tensor(sym112_mask, device=x.device)
    if mask.shape != (112, 112) or mask.dtype != torch.bool:
        raise ValueError("Expected boolean (112, 112) SYM112 support mask.")
    cropped = x.masked_fill(~mask, 0.0)
    if not training:
        if flip_draw is not None:
            raise ValueError("Test-time augmentation is disallowed under the blind protocol.")
        return cropped
    if flip_draw is None:
        raise ValueError("Training requires one explicit Bernoulli mirror indicator per event.")
    draws = torch.as_tensor(flip_draw, device=x.device)
    if draws.shape != (len(x),):
        raise ValueError(f"Expected ({len(x)},) mirror indicators, got {tuple(draws.shape)}")
    if draws.dtype != torch.bool and not torch.all((draws == 0) | (draws == 1)).item():
        raise ValueError("Mirror indicators must be booleans or 0/1.")
    sign = x.new_tensor([-1.0, 1.0, 1.0]).view(1, 1, 3, 1, 1)
    return torch.where(draws.bool().view(-1, 1, 1, 1, 1), cropped.flip((-1,)) * sign, cropped)


class TemporalFlowNet(nn.Module):
    """
    Shared 8-step locality-preserving CNN + per-region additive temporal attention (89,811 parameters).
    Used by RefFlow-9F (onset-referenced flow) and StepFlow-9F (adjacent-step flow).
    """

    def __init__(self, num_classes: int = 3):
        super().__init__()
        # The frozen constructor initialized the whole keyframe module before reusing its encoder.
        # Preserve that random draw order for the reference training seeds.
        self.encoder = SymFlow3F(num_classes=3).encoder
        self.project = nn.Sequential(nn.Linear(96, 64), nn.GELU(), nn.LayerNorm(64))
        self.key = nn.Linear(64, 32)
        self.tpos = nn.Parameter(torch.empty(1, NUM_STEPS, 1, 32))
        nn.init.normal_(self.tpos, std=0.02)
        self.score = nn.Linear(32, 1, bias=False)
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(6 * 64, num_classes)

    def step_features(self, x: torch.Tensor) -> torch.Tensor:
        _check_temporal_tensor(x)
        b = len(x)
        y = self.encoder(x.reshape(b * NUM_STEPS, 3, 112, 112))
        grid = y.permute(0, 2, 3, 1).contiguous()
        return anatomical_means(self.project(grid)).reshape(b, NUM_STEPS, 6, 64)

    def forward_with_attention(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.step_features(x)  # (B, 8, 6, 64)
        logits_attn = self.score(torch.tanh(self.key(z) + self.tpos)).squeeze(-1)  # (B, 8, 6)
        weights = logits_attn.softmax(dim=1)
        pooled = (weights.unsqueeze(-1) * z).sum(dim=1)  # (B, 6, 64)
        return self.out(self.drop(pooled.flatten(1))), weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_attention(x)[0]
