"""Model registry for confound-controlled compact baselines and reference paradigms."""
from __future__ import annotations

import torch.nn as nn

from .comparative_baselines import ResNet18Flow, Shallow3SFlow
from .refflow_9f import TemporalFlowNet, apply_temporal_transform
from .symflow_3f import (
    ChannelNorm,
    SymFlow3F,
    SymFlow6RegAttn,
    SymFlowResSE,
    anatomical_means,
    apply_keyframe_transform,
)

MODEL_SPECS = {
    "refflow_9f": "89,811-param 9-frame onset-referenced apex-free CNN + per-region temporal attention",
    "stepflow_9f": "89,811-param 9-frame adjacent-step ablation counterpart",
    "symflow_3f": "93,587-param 3-frame keyframe symmetric continuous-flow CNN",
    "symflow_6reg_attn": "181,907-param 6-region self-attention ablation variant",
    "symflow_resse": "607,334-param wide residual squeeze-and-excitation ablation variant",
    "resnet18_flow": "11,178,051-param global-pooled ResNet-18 dual-phase optical-flow baseline",
    "shallow_3s": "1,683-param 28x28 three-stream shallow CNN baseline",
}


def build_model(name: str, num_classes: int = 3, pretrained_imagenet: bool = False) -> nn.Module:
    """Instantiate any bundled benchmark or ablation model by canonical identifier."""
    key = name.strip().lower()
    if pretrained_imagenet and key != "resnet18_flow":
        raise ValueError("Only resnet18_flow supports ImageNet initialization.")
    if key in ("mroi_pyr_l", "mroi_pyr_s", "mroi_pyr_s_signed", "mroi_pyr_s_macro"):
        raise ValueError("The 28x28 multi-ROI pyramid baseline (Zhang et al., ICCV 2025) is not bundled in this release.")
    if key in ("refflow_9f", "stepflow_9f"):
        return TemporalFlowNet(num_classes=num_classes)
    if key == "symflow_3f":
        return SymFlow3F(num_classes=num_classes)
    if key == "symflow_6reg_attn":
        return SymFlow6RegAttn(num_classes=num_classes)
    if key == "symflow_resse":
        return SymFlowResSE(num_classes=num_classes)
    if key == "resnet18_flow":
        return ResNet18Flow(num_classes=num_classes, pretrained=pretrained_imagenet)
    if key == "shallow_3s":
        return Shallow3SFlow(num_classes=num_classes)
    raise ValueError(f"Unknown model name {name!r}. Valid choices: {sorted(MODEL_SPECS)}")


def count_trainable_parameters(model: nn.Module) -> int:
    """Return exact count of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = [
    "MODEL_SPECS",
    "build_model",
    "count_trainable_parameters",
    "ChannelNorm",
    "anatomical_means",
    "SymFlow3F",
    "SymFlow6RegAttn",
    "SymFlowResSE",
    "TemporalFlowNet",
    "ResNet18Flow",
    "Shallow3SFlow",
    "apply_keyframe_transform",
    "apply_temporal_transform",
]
