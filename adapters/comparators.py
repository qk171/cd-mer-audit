"""Build the four manuscript comparators using the audited model code.

Pass a local upstream checkout or the pinned module itself. Nothing is downloaded.
Run from the release root with: python -m adapters.comparators --help
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import ModuleType

import torch
from torch import nn
from torch.nn import functional as F

from .featref import FeatRef

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / 'configs' / 'comparators.json').read_text(encoding='utf-8'))


def load_upstream(name, checkout_or_file):
    """Check the frozen source fingerprint before executing a supplied file."""
    spec = CONFIG['models'][name]
    if checkout_or_file is None:
        raise ValueError(f"Provide a checkout of {spec['repository']} at {spec['commit']}")
    path = Path(checkout_or_file)
    if path.is_dir():
        path = path / spec['module']
    source = path.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(source).hexdigest() != spec['module_sha256_lf']:
        raise ValueError(f'Unexpected contents of {path}; expected {spec["repository"]}@{spec["commit"]}:{spec["module"]}')
    module = ModuleType('_mer_upstream_' + name)
    module.__file__ = str(path.resolve())
    exec(compile(source, str(path), 'exec'), module.__dict__)
    return module


class AMNetOF(nn.Module):
    """Optical-flow branch with the audited native-resolution head."""
    def __init__(self, upstream):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2, 180, 3, stride=2, padding=1, bias=False),
                                  nn.BatchNorm2d(180), nn.ReLU(inplace=True))
        self.feature = upstream.resnet18_pos_attention()
        self.feature.fc = nn.Identity()  # Upstream forward returns the feature map before fc.
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(512 * 7 * 7, 3))

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (2, 112, 112):
            raise ValueError(f'AMNet-OF requires B x 2 x 112 x 112, got {tuple(x.shape)}')
        return self.classifier(self.feature(self.conv(x)))


def build_model(name, upstream=None):
    if name == 'featref':
        model = FeatRef(num_classes=3)
    elif name == 'htnet':
        mod = load_upstream(name, upstream)
        model = mod.HTNet(image_size=28, patch_size=7, dim=256, heads=3,
                          num_hierarchies=3, block_repeats=(2, 2, 10), num_classes=3)
    elif name == 'dvaw_mc':
        model = load_upstream(name, upstream).MotionClassifier(in_channels=3, num_classes=3)
    elif name == 'amnet_of':
        model = AMNetOF(load_upstream(name, upstream))
    else:
        raise ValueError(f'Unknown comparator: {name}')
    actual = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if actual != CONFIG['models'][name]['parameters']:
        raise ValueError(f'Unexpected trainable parameter count for {name}: {actual}')
    return model


def prepare_input(name, encoded, mask):
    """Convert the audited two-phase encoded tensor to model input, on CPU.

    encoded: B x 2 x 3 x 112 x 112 in (u, v, strain) order, before the
    release-specific horizontal reflection. The optical-flow encoder is upstream.
    """
    if name not in CONFIG['models']:
        raise ValueError(f'Unknown comparator: {name}')
    if encoded.ndim != 5 or tuple(encoded.shape[1:]) != (2, 3, 112, 112):
        raise ValueError(f'Expected B x 2 x 3 x 112 x 112; got {tuple(encoded.shape)}')
    mask = torch.as_tensor(mask, dtype=torch.bool, device='cpu')
    if tuple(mask.shape) != (112, 112) or not mask.any():
        raise ValueError('Expected a nonempty 112 x 112 support mask')
    onset = torch.as_tensor(encoded[:, 0], dtype=torch.float32, device='cpu').clone()
    onset[:, :, ~mask] = 0
    if not torch.isfinite(onset).all():
        raise ValueError('Nonfinite value inside the support mask')
    if name == 'amnet_of':
        return onset[:, :2].contiguous()
    return F.interpolate(onset, size=(28, 28), mode='area').contiguous()


def loss_for(model, name, x, y):
    if name == 'featref':
        logits, proposal = model(x, return_aux=True)
        cls = F.cross_entropy(logits, y)
        return cls + model.lam * F.binary_cross_entropy_with_logits(proposal, F.one_hot(y, num_classes=3).float()), logits
    logits = model(x)
    return F.cross_entropy(logits, y), logits


def optimizer_for(model, name):
    spec = CONFIG['models'][name]
    cls = {'Adam': torch.optim.Adam, 'AdamW': torch.optim.AdamW}[spec['optimizer']]
    opt = cls(model.parameters(), lr=spec['lr'], weight_decay=spec['weight_decay'])
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CONFIG['common']['T_max'], eta_min=spec['eta_min'])


def main():
    parser = argparse.ArgumentParser(description='Check a comparator on synthetic zeros on CPU; no training or data access.')
    parser.add_argument('model', choices=tuple(CONFIG['models']))
    parser.add_argument('--upstream', type=Path, help='Local checkout root or specific pinned module file.')
    args = parser.parse_args()
    torch.set_num_threads(1); torch.manual_seed(2031)
    model = build_model(args.model, args.upstream).eval()
    with torch.inference_mode():
        x = prepare_input(args.model, torch.zeros(1, 2, 3, 112, 112), torch.ones(112, 112, dtype=torch.bool))
        logits = model(x)
    if tuple(logits.shape) != (1, 3) or not torch.isfinite(logits).all():
        raise RuntimeError('Invalid output from synthetic input')
    print(f"{args.model}: {CONFIG['models'][args.model]['parameters']:,} trainable parameters; {tuple(x.shape)} -> {tuple(logits.shape)}")


if __name__ == '__main__':
    main()

