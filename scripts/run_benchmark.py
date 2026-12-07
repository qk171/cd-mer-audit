#!/usr/bin/env python3
"""Prepare split identities, fit all checkpoints, then predict without labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mer_audit.training.protocol_io import (PROTOCOLS, cell_path, check, copy_training_for_prediction, digest,
    load_plan, model_paths, new_dir, prepare_store, read_events, read_labels, seal, splits, store_index,
    verify, write_json)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for cmd in ('prepare', 'splits', 'train', 'predict'):
        a = sub.add_parser(cmd, help={'prepare': 'Convert unlabeled NPZ archives to private, indexed event stores.', 'splits': 'Export private fold ID lists.', 'train': 'Fit and seal every requested model, seed and fold.', 'predict': 'Verify complete training seal, predict and seal the complete batch.'}[cmd])
        a.add_argument('--features', nargs='+', required=True, metavar='MODEL=NPZ' if cmd == 'prepare' else 'MODEL=STORE')
        a.add_argument('--out-dir', type=Path, required=True, help='A new output directory, or the existing training run for predict.')
        if cmd in ('splits', 'train'):
            a.add_argument('--protocol', choices=PROTOCOLS, required=True)
        if cmd in ('train', 'predict'):
            a.add_argument('--sym-mask', type=Path, default=ROOT / 'masks' / 'SYM112.npy')
            a.add_argument('--device', choices=('cpu','cuda'), default='cuda')
        if cmd == 'predict':
            a.add_argument('--retry-to', type=Path, help='After interruption, regenerate the complete prediction batch in a new directory from the sealed training run.')
        if cmd == 'train':
            a.add_argument('--seeds', nargs='+', type=int, default=list(range(2031, 2036)))
            a.add_argument('--source-labels', type=Path, required=True, help='Directory of per-fold source-only CSVs.')
            a.add_argument('--record-trajectories', action='store_true', help='Composite retrospective audit only; saves 60 source checkpoints per cell.')
    return p.parse_args()


def main():
    args = parse_args()
    root = args.out_dir
    paths = model_paths(args.features)
    if args.command == 'prepare':
        new_dir(root)
        for model, archive in paths.items():
            prepare_store(archive, model, root / model)
        print(f'Prepared {len(paths)} private feature store(s) in {root}.')
        return
    indexed = {m: store_index(p, m) for m, p in paths.items()}
    metadata = {m: ix['events'] for m, (ix, _) in indexed.items()}
    cohort = next(iter(metadata.values()))
    check(all(meta == cohort for meta in metadata.values()), 'Models must cover identical event IDs and subject/corpus assignments.')
    if args.command == 'splits':
        folds = splits(args.protocol, cohort)
        new_dir(root)
        for key, (source, target) in folds.items():
            write_json(root / (key + '.json'), {'source_label_file': key + '.csv', 'source_ids': source, 'target_ids': target})
        return
    mask = np.load(args.sym_mask, allow_pickle=False)
    check(mask.shape == (112, 112) and mask.dtype.kind in 'bui' and np.isin(mask, (0, 1)).all() and np.any(mask)
          and np.array_equal(mask, mask[:, ::-1]), 'SYM112 must be a nonempty, bilaterally symmetric binary 112 x 112 mask.')
    mask_hash = digest(args.sym_mask)
    index_hashes = {m: sha for m, (_, sha) in indexed.items()}
    if args.command == 'train':
        check(len(set(args.seeds)) == len(args.seeds) and all(0 <= s < 2**32 for s in args.seeds), 'Seeds must be unique unsigned 32-bit integers.')
        check(not args.record_trajectories or args.protocol == 'composite', 'Retrospective trajectories require Composite LOSO.')
        folds = splits(args.protocol, cohort)
        source_hashes = {key: digest(args.source_labels / (key + '.csv')) for key in folds}
        plan = {'format': 1, 'protocol': args.protocol, 'models': list(paths), 'seeds': args.seeds,
                'record_trajectories': args.record_trajectories, 'events': cohort, 'feature_index_sha256': index_hashes,
                'mask_sha256': mask_hash, 'source_labels_sha256': source_hashes}
        new_dir(root)
        write_json(root / 'plan.json', plan)
    else:
        plan = load_plan(root)
        check(index_hashes == plan['feature_index_sha256'] and mask_hash == plan['mask_sha256'] and cohort == plan['events'], 'Inputs differ from the frozen training run.')
        verify(root, plan, 'training')
        previous = root / 'predictions.json'
        if previous.exists():
            # A crash during the old exclusive JSON write can leave a truncated manifest.
            try:
                with previous.open(encoding='utf-8') as f:
                    json.load(f)
            except json.JSONDecodeError:
                check(args.retry_to is not None, 'Incomplete prediction manifest. Retry in a new directory with --retry-to.')
            else:
                raise ValueError('This run already has a prediction manifest. Verify it before scoring.')
        if args.retry_to is not None:
            copy_training_for_prediction(root, args.retry_to, plan)
            root = args.retry_to
        folds = splits(plan['protocol'], plan['events'])
    from mer_audit.training.blind_trainer import predict, train
    for name, path in paths.items():
        for seed in plan['seeds']:
            for key, (source, target) in folds.items():
                cell = root / cell_path(name, seed, key)
                ckpt = cell / 'checkpoint.pt'
                if args.command == 'train':
                    label_file = args.source_labels / (key + '.csv')
                    check(digest(label_file) == plan['source_labels_sha256'][key], 'Source label file changed during training.')
                    y = read_labels(label_file, source)
                    new_dir(cell)
                    train(name, read_events(path, indexed[name][0], source), [y[e] for e in source], [cohort[e][0] for e in source],
                          [cohort[e][1] for e in source], seed, mask, args.device, plan['record_trajectories'], ckpt)
                else:
                    prediction_path = cell / 'predictions.npz'
                    if prediction_path.exists() or (cell / 'trajectory.npz').exists():
                        raise ValueError('Partial prediction files exist. Use --retry-to with a new directory.')
                    fixed, traj = predict(name, seed, read_events(path, indexed[name][0], target), mask, args.device, ckpt, plan['record_trajectories'])
                    for file, values in [('predictions.npz', fixed), ('trajectory.npz', traj)]:
                        if values is not None:
                            with (cell / file).open('xb') as f:
                                np.savez_compressed(f, event_id=np.asarray(target), logits=values)
    stage = 'training' if args.command == 'train' else 'predictions'
    seal(root, plan, stage)
    print(f'Sealed {stage}: {root / (stage + ".json")}')


if __name__ == '__main__':
    main()

