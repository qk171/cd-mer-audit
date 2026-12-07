#!/usr/bin/env python3
"""Check the release assets; --models adds package-level checks without training."""
from __future__ import annotations

import argparse
import csv
import json
import hashlib
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def verify_assets(root: Path, *, release: bool = False) -> int:
    """Check every distributed file. In a staging directory also reject extra files."""
    declared = set()
    for line in (root / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([\w.-]+(?:/[\w.-]+)*)", line, re.ASCII)
        if not match:
            raise ValueError(f"Invalid SHA256SUMS entry: {line!r}")
        expected, name = match.groups()
        if (any(part in ('.', '..') for part in name.split('/')) or name in declared
                or name == 'SHA256SUMS'):
            raise ValueError(f"Duplicate or invalid entry: {name}")
        declared.add(name)
        path = root / name
        if not path.is_file() or path.is_symlink() or path.resolve() != root.resolve().joinpath(name):
            raise ValueError(f"Missing or linked release file: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
    files = {p.relative_to(root).as_posix() for folder in ("masks", "results")
             for p in (root / folder).rglob("*") if p.is_file()}
    asset_entries = {p for p in declared if p.startswith(('masks/', 'results/'))}
    if not declared or files != asset_entries:
        raise ValueError(f"Inventory mismatch in masks/ or results/: {sorted(files ^ asset_entries)}")
    if release:
        # A source checkout may contain private runs or generated plots. An upload must not.
        expected_files = declared | {'SHA256SUMS'}
        actual = {p.relative_to(root).as_posix() for top in root.iterdir() if top.name != '.git'
                  for p in ([top] if top.is_symlink() or not top.is_dir() else top.rglob('*'))
                  if p.is_file() or p.is_symlink()}
        if actual != expected_files:
            raise ValueError(f"Unexpected or missing release files: {sorted(actual ^ expected_files)}")
    print(f"Verified {len(declared)} release files against SHA256SUMS.")
    return len(declared)


def verify_comparator_counts(root: Path) -> None:
    names = {"featref": "FeatRef", "htnet": "HTNet", "amnet_of": "AMNet-OF", "dvaw_mc": "DVAW-MC"}
    models = json.loads((root / "configs/comparators.json").read_text(encoding="utf-8"))["models"]
    with (root / "results/model_parameters.csv").open(encoding="ascii", newline="") as stream:
        records = list(csv.DictReader(stream))
    counts = {row["model"]: int(row["parameters"]) for row in records}
    if len(counts) != len(records) or set(models) != set(names):
        raise ValueError("Unexpected comparator or duplicate parameter row")
    for key, display in names.items():
        if counts.get(display) != models[key]["parameters"]:
            raise ValueError(f"{display}: results/model_parameters.csv disagrees with the adapter configuration")
    print("Verified four comparator parameter counts against the adapter configuration.")


def verify_models() -> None:
    import numpy as np
    import torch
    from mer_audit.models import (apply_keyframe_transform, apply_temporal_transform,
                                  build_model, count_trainable_parameters)

    for name, shape, dtype, active in (
        ("common_support_224", (224, 224), np.uint8, 38733),
        ("SYM112", (112, 112), np.bool_, 9004),
    ):
        mask = np.load(ROOT / "masks" / f"{name}.npy", allow_pickle=False)
        if mask.shape != shape or mask.dtype != dtype or np.count_nonzero(mask) != active:
            raise ValueError(f"Incorrect mask geometry: {name}")
    if not np.array_equal(mask, mask[:, ::-1]):
        raise ValueError("SYM112 is not symmetric")
    counts = {"symflow_3f": 93587, "refflow_9f": 89811, "stepflow_9f": 89811,
              "symflow_6reg_attn": 181907, "symflow_resse": 607334,
              "resnet18_flow": 11178051, "shallow_3s": 1683}
    # Meta tensors hold shapes only; parameter checks need no weight storage.
    with torch.device("meta"):
        for model, expected in counts.items():
            actual = count_trainable_parameters(build_model(model, pretrained_imagenet=False))
            if actual != expected:
                raise ValueError(f"{model}: {actual:,} parameters, expected {expected:,}")
    mask_t = torch.from_numpy(mask)
    for phases, transform in ((2, apply_keyframe_transform), (8, apply_temporal_transform)):
        values = torch.arange(phases * 3 * 112 * 112, dtype=torch.float32).reshape(1, phases, 3, 112, 112)
        mirrored = transform(values, mask_t, training=True, flip_draw=torch.ones(1, dtype=torch.int64))
        expected = values.masked_fill(~mask_t, 0).flip((-1,))
        expected[:, :, 0] *= -1
        if not torch.equal(mirrored, expected):
            raise ValueError(f"Incorrect horizontal reflection for {phases} fields")
    print(f"Verified both masks, {len(counts)} model parameter counts and signed reflection for both inputs.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true", help="also verify architecture counts and signed reflection")
    parser.add_argument("--release", action="store_true", help="also check a clean upload directory for unlisted files")
    args = parser.parse_args()
    verify_assets(ROOT, release=args.release)
    verify_comparator_counts(ROOT)
    if args.models:
        verify_models()


if __name__ == "__main__":
    main()
