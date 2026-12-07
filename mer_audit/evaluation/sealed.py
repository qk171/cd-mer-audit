"""Read the entire prediction batch and validate every fold before opening any scoring labels."""
from collections import defaultdict

import numpy as np

from ..training.protocol_io import cell_path, checked_logits, load_plan, splits, verify
from .stats_and_audit import confusion_matrix_3c, metrics_from_confusion


def read_sealed(root):
    plan = load_plan(root)
    verify(root, plan, 'predictions')
    verify(root, plan, 'training')
    folds = splits(plan['protocol'], plan['events'])
    preds, traj = {}, {}
    for name in plan['models']:
        for seed in plan['seeds']:
            for fold, (_, ids) in folds.items():
                key = name, seed, fold
                cell = root / cell_path(*key)
                preds[key] = checked_logits(cell / 'predictions.npz', ids)
                if plan['record_trajectories']:
                    traj[key] = checked_logits(cell / 'trajectory.npz', ids, True)
    return plan, folds, preds, traj


def collect_subjects(meta, ids):
    groups = defaultdict(list)
    for eid in ids:
        db, sub = meta[eid]
        groups[db, sub].append(eid)
    strata = {db: sorted(s for s in groups if s[0] == db) for db, _ in sorted(groups)}
    return groups, strata


def measure(cm, db):
    m = metrics_from_confusion(cm)
    if m is None:
        raise ValueError(f'Missing reference class in {db}; three-class metrics are undefined.')
    return {**{k: m[k] for k in ('uar', 'uf1', 'accuracy')}, **dict(zip(('recall_negative', 'recall_positive', 'recall_surprise'), m['recalls']))}


def seed_scores(subject_cms, strata, protocol):
    db_cm = {db: sum(subject_cms[s] for s in subjects) for db, subjects in strata.items()}
    metrics = {db: measure(cm, db) for db, cm in db_cm.items()}
    if protocol == 'composite':
        aggregate = measure(sum(db_cm.values()), 'pooled Composite')
    else:
        aggregate = {k: float(np.mean([m[k] for m in metrics.values()])) for k in next(iter(metrics.values()))}
    return {**metrics, 'aggregate': aggregate}


def model_scores(name, plan, folds, preds, truth):
    groups, strata = collect_subjects(plan['events'], truth)
    cms = {s: [] for s in groups}
    rows, aggregates = [], []
    for seed in plan['seeds']:
        predicted = {eid: int(pr) for fold, (_, ids) in folds.items()
                     for eid, pr in zip(ids, preds[name, seed, fold].argmax(axis=-1), strict=True)}
        one = {s: confusion_matrix_3c([truth[i] for i in ids], [predicted[i] for i in ids]) for s, ids in groups.items()}
        for s, cm in one.items():
            cms[s].append(cm)
        scores = seed_scores(one, strata, plan['protocol'])
        aggregates.append(scores['aggregate'])
        for scope, m in scores.items():
            rows.append({'protocol': plan['protocol'], 'model': name, 'seed': seed, 'scope': scope, **m})
    return rows, aggregates, cms, strata

