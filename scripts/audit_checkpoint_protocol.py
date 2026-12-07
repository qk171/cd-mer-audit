#!/usr/bin/env python3
"""Retrospective, per-seed Composite peak audit; never a blind performance estimate."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mer_audit.evaluation.sealed import read_sealed
from mer_audit.evaluation.stats_and_audit import audit_composite_trajectories
from mer_audit.training.protocol_io import check, digest, read_labels, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--labels', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--seed', required=True, type=int)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    plan, folds, predictions, trajectories = read_sealed(a.run_dir)
    check(plan['protocol'] == 'composite' and plan['record_trajectories'], 'A sealed Composite trajectory batch is required.')
    check(a.model in plan['models'] and a.seed in plan['seeds'], 'Unknown model or seed.')
    labels = read_labels(a.labels, [eid for _, ids in folds.values() for eid in ids])
    epoch, fixed, truth, databases = {}, {}, {}, {}
    for fold, (_, ids) in folds.items():
        key = a.model, a.seed, fold
        epoch[fold], fixed[fold] = trajectories[key], predictions[key]
        truth[fold] = np.array([labels[eid] for eid in ids])
        databases[fold] = plan['events'][ids[0]][0]
    report = audit_composite_trajectories(subject_epoch_logits=epoch, subject_blind_logits=fixed,
                                         subject_labels=truth, subject_db=databases)
    report.update(model=a.model, seed=a.seed, predictions_manifest_sha256=digest(a.run_dir / 'predictions.json'),
        labels_sha256=digest(a.labels), interpretation='Retrospective label-dependent audit; no cross-seed estimate.')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.output, report)
    print(f'Wrote retrospective comparison to {a.output}.')


if __name__ == '__main__':
    main()

