"""
SymFlow-3F (93,587 parameters) and controlled 112x112 3-frame spatial ablation models.

Preserves spatial AU locality via pixel-wise ChannelNorm and parameter-free disjoint 3x2
anatomical pooling, paired with bilaterally symmetric SYM112 masking and sign-consistent
horizontal mirroring (sigma = [-1, +1, +1]).
"""
from __future__ import annotations

import torch
from torch import nn


def anatomical_means(x: torch.Tensor) -> torch.Tensor:
    """
    Partition a BHWC feature grid into 6 disjoint anatomical zones (3 rows x 2 hemispheres):
    upper brows/eyes, middle nose/cheeks, and lower mouth/chin across left and right sides.
    Returns tensor of shape (B, 6, C).
    """
    if x.ndim != 4 or min(x.shape[1:3]) < 3:
        raise ValueError(f"Expected BHWC face feature grid with H,W >= 3, got {tuple(x.shape)}")
    h, w = x.shape[1:3]
    return torch.stack(
        [
            x[:, (r * h) // 3 : ((r + 1) * h) // 3, (c * w) // 2 : ((c + 1) * w) // 2].mean((1, 2))
            for r in range(3)
            for c in range(2)
        ],
        dim=1,
    )


class ChannelNorm(nn.Module):
    """Pixel-wise channel normalization at each (y, x) location without batch-statistic drift."""

    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


def build_locality_cnn_trunk(channels: tuple[int, ...] = (3, 16, 32, 64, 96)) -> nn.Sequential:
    """4-stage strided convolutional trunk mapping (N, 3, 112, 112) -> (N, 96, 7, 7)."""
    layers: list[nn.Module] = []
    for idx, (c_in, c_out) in enumerate(zip(channels, channels[1:])):
        kernel = 5 if idx == 0 else 3
        layers.extend(
            (
                nn.Conv2d(c_in, c_out, kernel, stride=2, padding=kernel // 2, bias=False),
                ChannelNorm(c_out),
                nn.GELU(),
            )
        )
    return nn.Sequential(*layers)


def _check_keyframe_tensor(x: torch.Tensor) -> None:
    if x.ndim != 5 or tuple(x.shape[1:]) != (2, 3, 112, 112) or x.dtype != torch.float32:
        raise ValueError(f"Expected float32 tensor of shape (B, 2, 3, 112, 112), got {tuple(x.shape)} ({x.dtype})")


def apply_keyframe_transform(
    x: torch.Tensor,
    sym112_mask: torch.Tensor,
    training: bool = False,
    flip_draw: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Apply bilaterally symmetric inner-face mask SYM112 at train and eval time, and optional
    event-level sign-consistent horizontal mirroring (sigma = [-1, +1, +1]) during training.
    Test-time augmentation is strictly prohibited.
    """
    _check_keyframe_tensor(x)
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


class SymFlow3F(nn.Module):
    """
    Three-frame (onset, apex, offset) confound-controlled baseline (93,587 trainable parameters).
    """

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.encoder = build_locality_cnn_trunk((3, 16, 32, 64, 96))
        self.project = nn.Sequential(nn.Linear(192, 64), nn.GELU(), nn.LayerNorm(64))
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(6 * 64, num_classes)

    def regional_features(self, x: torch.Tensor) -> torch.Tensor:
        _check_keyframe_tensor(x)
        b = x.shape[0]
        y = self.encoder(x.reshape(b * 2, 3, 112, 112))
        grid = y.reshape(b, 2, 96, 7, 7).permute(0, 3, 4, 1, 2).reshape(b, 7, 7, 192)
        return anatomical_means(self.project(grid))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.drop(self.regional_features(x).flatten(1)))


# ---------------------------------------------------------------------------
# Controlled 112x112 Architectural Ablation Variants (Supplementary Section S-I / Fig. S-1(B))
# ---------------------------------------------------------------------------
def _regional_mean_max(grid: torch.Tensor) -> torch.Tensor:
    h, w = grid.shape[1:3]
    bins = [grid[:, (r * h) // 3 : ((r + 1) * h) // 3, (c * w) // 2 : ((c + 1) * w) // 2] for r in range(3) for c in range(2)]
    return torch.stack([torch.cat((z.mean((1, 2)), z.amax((1, 2))), dim=-1) for z in bins], dim=1)


class SymFlow6RegAttn(nn.Module):
    """Ablation variant adding 6-region self-attention readout (181,907 parameters)."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        base = SymFlow3F(num_classes=num_classes)
        self.encoder = base.encoder
        self.project = base.project
        self.combine = nn.Linear(128, 96)
        self.position = nn.Parameter(torch.empty(1, 6, 96))
        nn.init.normal_(self.position, std=0.02)
        self.norm_attn = nn.LayerNorm(96)
        self.attn = nn.MultiheadAttention(96, 4, dropout=0.0, batch_first=True)
        self.norm_ff = nn.LayerNorm(96)
        self.ff = nn.Sequential(nn.Linear(96, 192), nn.GELU(), nn.Linear(192, 96))
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(6 * 96, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_keyframe_tensor(x)
        b = len(x)
        y = self.encoder(x.reshape(b * 2, 3, 112, 112))
        grid = y.reshape(b, 2, 96, 7, 7).permute(0, 3, 4, 1, 2).reshape(b, 7, 7, 192)
        t = self.combine(_regional_mean_max(self.project(grid))) + self.position
        u = self.norm_attn(t)
        t = t + self.attn(u, u, u, need_weights=True)[0]
        t = t + self.ff(self.norm_ff(t))
        return self.out(self.drop(t.flatten(1)))


class _ResidualSEBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, first: bool = False):
        super().__init__()
        k = 5 if first else 3
        self.conv1 = nn.Conv2d(c_in, c_out, k, 2, k // 2, bias=False)
        self.norm1 = ChannelNorm(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.norm2 = ChannelNorm(c_out)
        self.skip = nn.Sequential(nn.Conv2d(c_in, c_out, 1, 2, bias=False), ChannelNorm(c_out))
        self.se = nn.Sequential(
            nn.Linear(c_out, max(4, c_out // 8)),
            nn.GELU(),
            nn.Linear(max(4, c_out // 8), c_out),
            nn.Sigmoid(),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.norm2(self.conv2(self.act(self.norm1(self.conv1(x)))))
        w = self.se(v.mean((2, 3)))[:, :, None, None]
        return self.act(self.skip(x) + v * w)


class SymFlowResSE(nn.Module):
    """Ablation variant adding residual squeeze-and-excitation blocks (607,334 parameters)."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        widths = [9, 32, 56, 96, 160]
        self.encoder = nn.Sequential(
            *[_ResidualSEBlock(a, b, first=(i == 0)) for i, (a, b) in enumerate(zip(widths, widths[1:]))]
        )
        self.project = nn.Sequential(nn.Linear(160, 64), nn.GELU(), nn.LayerNorm(64))
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(6 * 64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_keyframe_tensor(x)
        scale = x.new_tensor([0.25, 0.25, 0.10]).view(1, 3, 1, 1)
        p, q = x.unbind(dim=1)
        diff = 0.5 * (p.sinh() * scale - q.sinh() * scale)
        coupled = torch.cat((p, q, torch.asinh(diff / scale)), dim=1)
        y = self.encoder(coupled)
        reg = anatomical_means(self.project(y.permute(0, 2, 3, 1)))
        return self.out(self.drop(reg.flatten(1)))
