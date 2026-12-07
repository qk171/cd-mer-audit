"""Reference implementation of the 60-epoch compact model training recipe."""
from __future__ import annotations

from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from ..models import apply_keyframe_transform, apply_temporal_transform, build_model
from .protocol_io import MODELS, check


def sampling_weights(domains, labels, subjects):
    """Uniform domain, then present class, then subject, then event."""
    rows = list(zip(domains, labels, subjects, strict=True))
    freq = Counter(rows)
    nsub = Counter((d, c) for d, c, _ in freq)
    nclass = Counter(d for d, _ in nsub)
    return torch.tensor([1 / (len(nclass) * nclass[d] * nsub[d, c] * freq[d, c, s])
                         for d, c, s in rows], dtype=torch.float64)


def transform(name):
    check(name in MODELS, 'Only the two compact models have public training recipes.')
    return apply_keyframe_transform if name == 'symflow_3f' else apply_temporal_transform


def prepare(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def train(name, x, labels, domains, subjects, seed, mask, device, archive_epochs, path):
    """Fit only the supplied source rows; no held-out feature or label argument exists."""
    prepare(seed)
    check(set(labels) == {0, 1, 2}, 'Source set lacks one of the three classes.')
    weights = sampling_weights(domains, labels, subjects)
    net = build_model(name).to(device)
    aug = transform(name)
    mask = torch.as_tensor(mask, dtype=torch.bool, device=device)
    x, y = torch.from_numpy(x), torch.tensor(labels, dtype=torch.long)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 60, eta_min=3e-6)
    sample = torch.Generator().manual_seed(seed)
    mirror = torch.Generator().manual_seed(seed + 100003)
    average, states = {}, []
    for epoch in range(1, 61):
        net.train()
        for idx in torch.multinomial(weights, len(labels), True, generator=sample).split(16):
            flips = torch.rand(len(idx), generator=mirror) < .5
            batch = aug(x[idx].to(device), mask, training=True, flip_draw=flips.to(device))
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(batch), y[idx].to(device))
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite source loss.')
            loss.backward()
            opt.step()
        sch.step()
        if archive_epochs or epoch >= 51:
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if archive_epochs:
                states.append(state)
            if epoch >= 51:
                for k, v in state.items():
                    average[k] = average.get(k, 0) + v / 10 if v.is_floating_point() else v.clone()
    with path.open('xb') as f:
        torch.save({'model': name, 'seed': seed, 'state': average, 'epochs': states}, f)


@torch.inference_mode()
def predict(name, seed, x, mask, device, path, archive_epochs):
    prepare(seed)
    payload = torch.load(path, map_location='cpu', weights_only=True)
    check(payload['model'] == name and payload['seed'] == seed and len(payload['epochs']) == (60 if archive_epochs else 0), 'Checkpoint metadata mismatch.')
    net = build_model(name).to(device).eval()
    mask = torch.as_tensor(mask, dtype=torch.bool, device=device)
    data = torch.from_numpy(x)
    aug = transform(name)

    def infer(state):
        net.load_state_dict(state)
        out = torch.cat([net(aug(b.to(device), mask, training=False)).cpu() for b in data.split(16)])
        check(bool(torch.isfinite(out).all()), 'Non-finite prediction.')
        return out.numpy().astype(np.float32)

    fixed = infer(payload['state'])
    trajectory = np.stack([infer(state) for state in payload['epochs']]) if archive_epochs else None
    return fixed, trajectory

