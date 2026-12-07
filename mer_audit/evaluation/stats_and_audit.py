"""
Macro UAR / UF1 evaluation, paired 5-seed Student-t 95% confidence intervals,
Holm-Bonferroni adjustment, 10,000-draw stratified whole-subject cluster bootstrap (PCG64 2025),
and trajectory-matched Composite LOSO checkpoint-selection bias audit.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats

CLASS_NAMES = ("Negative", "Positive", "Surprise")
BOOTSTRAP_SEED: int = 2025
BOOTSTRAP_DRAWS: int = 10_000


def confusion_matrix_3c(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 3) -> np.ndarray:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError("Mismatched 1D y_true / y_pred arrays.")
    if any(a.dtype.kind not in 'iu' or np.any((a < 0) | (a >= num_classes)) for a in (y_true, y_pred)):
        raise ValueError("Class IDs must be integers in range.")
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def metrics_from_confusion(cm: np.ndarray) -> dict | None:
    """
    Compute macro UAR (%), macro UF1 (%), overall accuracy (%), and class-wise recalls/F1s.
    Returns None if any ground-truth class has zero support in a bootstrap resample.
    """
    cm = np.asarray(cm, dtype=np.float64)
    support = cm.sum(axis=1)
    if np.any(support <= 0):
        return None
    pred_totals = cm.sum(axis=0)
    tp = np.diag(cm)
    recalls = tp / support
    denom = support + pred_totals
    f1s = np.where(denom > 0, (2.0 * tp) / denom, 0.0)
    return {
        "uar": float(recalls.mean() * 100.0),
        "uf1": float(f1s.mean() * 100.0),
        "accuracy": float(tp.sum() / support.sum() * 100.0),
        "recalls": [float(v * 100.0) for v in recalls],
        "f1s": [float(v * 100.0) for v in f1s],
        "confusion": cm.astype(int).tolist(),
    }


def paired_seed_student_t_ci(diffs_pp: Sequence[float]) -> tuple[float, float | None, float | None, float | None]:
    """
    Two-sided paired Student-t 95% confidence interval and p-value across paired random seeds.
    Returns (mean_pp, ci_low_pp, ci_high_pp, p_two_sided).
    """
    arr = np.asarray(diffs_pp, dtype=np.float64)
    n = len(arr)
    if arr.ndim != 1 or n == 0 or not np.isfinite(arr).all():
        raise ValueError("Expected one or more finite paired differences.")
    mean = float(arr.mean())
    if n == 1:
        return mean, None, None, None
    sd = float(arr.std(ddof=1))
    if sd == 0.0:
        p_val = 1.0 if mean == 0.0 else None
        return mean, mean, mean, p_val
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    t_stat = mean / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    return mean, mean - t_crit * se, mean + t_crit * se, p_val


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni family-wise error adjustment."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        running_max = max(running_max, min(1.0, (m - rank) * float(p_val)))
        adjusted[orig_idx] = running_max
    return adjusted


def paired_subject_cluster_bootstrap_ci(
    *,
    subject_cms_a: Dict[str, List[np.ndarray]],
    subject_cms_b: Dict[str, List[np.ndarray]],
    db_subjects: Dict[str, List[str]],
    pooling_mode: str = "lodo_equal_db",
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """
    10,000-draw within-database whole-subject cluster percentile bootstrap for (Model A - Model B).
    Each draw resamples subjects with replacement inside each database independently and applies
    the exact same subject draw across both models and all paired seeds.
    """
    if draws < 1 or pooling_mode not in ('composite_pooled', 'lodo_equal_db'):
        raise ValueError('Invalid pooling mode or bootstrap draw count.')
    rng = np.random.Generator(np.random.PCG64(seed))
    uar_diffs: List[float] = []
    uf1_diffs: List[float] = []
    undefined_draws = 0

    for _ in range(draws):
        sampled: Dict[str, List[str]] = {
            db: [subs[int(i)] for i in rng.integers(0, len(subs), size=len(subs))]
            for db, subs in sorted(db_subjects.items())
        }
        n_seeds = len(next(iter(subject_cms_a.values())))
        seed_uar_a, seed_uar_b = [], []
        seed_uf1_a, seed_uf1_b = [], []
        valid = True

        for s_idx in range(n_seeds):
            if pooling_mode == "composite_pooled":
                cm_a = sum(subject_cms_a[sub][s_idx] for subs in sampled.values() for sub in subs)
                cm_b = sum(subject_cms_b[sub][s_idx] for subs in sampled.values() for sub in subs)
                ma = metrics_from_confusion(cm_a)
                mb = metrics_from_confusion(cm_b)
                if ma is None or mb is None:
                    valid = False
                    break
                seed_uar_a.append(ma["uar"])
                seed_uar_b.append(mb["uar"])
                seed_uf1_a.append(ma["uf1"])
                seed_uf1_b.append(mb["uf1"])
            else:
                db_u_a, db_u_b, db_f_a, db_f_b = [], [], [], []
                for db, subs in sorted(sampled.items()):
                    cm_a = sum(subject_cms_a[sub][s_idx] for sub in subs)
                    cm_b = sum(subject_cms_b[sub][s_idx] for sub in subs)
                    ma = metrics_from_confusion(cm_a)
                    mb = metrics_from_confusion(cm_b)
                    if ma is None or mb is None:
                        valid = False
                        break
                    db_u_a.append(ma["uar"])
                    db_u_b.append(mb["uar"])
                    db_f_a.append(ma["uf1"])
                    db_f_b.append(mb["uf1"])
                if not valid:
                    break
                seed_uar_a.append(float(np.mean(db_u_a)))
                seed_uar_b.append(float(np.mean(db_u_b)))
                seed_uf1_a.append(float(np.mean(db_f_a)))
                seed_uf1_b.append(float(np.mean(db_f_b)))

        if not valid:
            undefined_draws += 1
            continue
        uar_diffs.append(float(np.mean(seed_uar_a) - np.mean(seed_uar_b)))
        uf1_diffs.append(float(np.mean(seed_uf1_a) - np.mean(seed_uf1_b)))

    u_lo, u_hi = map(float, np.percentile(uar_diffs, [2.5, 97.5])) if uar_diffs else (None, None)
    f_lo, f_hi = map(float, np.percentile(uf1_diffs, [2.5, 97.5])) if uf1_diffs else (None, None)
    return {
        "uar_ci_pp": [u_lo, u_hi],
        "uf1_ci_pp": [f_lo, f_hi],
        "valid_draws": len(uar_diffs),
        "undefined_draws": undefined_draws,
    }


def audit_composite_trajectories(
    *,
    subject_epoch_logits: Dict[str, np.ndarray],
    subject_blind_logits: Dict[str, np.ndarray],
    subject_labels: Dict[str, np.ndarray],
    subject_db: Dict[str, str],
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict:
    """
    Compare three Composite LOSO checkpoint conventions on identical 68-subject trajectories:
    1. Blind Terminal-Window Weight Average (`subject_blind_logits`)
    2. Unaveraged Final Epoch (`subject_epoch_logits[sub][-1]`)
    3. Retrospective per-subject peak (largest number of correct events, first tied epoch)

    Also computes the 10,000-draw stratified whole-subject cluster bootstrap 95% CI on
    (per-subject peak - blind terminal-window average).
    """
    blind_cms: Dict[str, List[np.ndarray]] = {}
    final_cms: Dict[str, List[np.ndarray]] = {}
    peak_cms: Dict[str, List[np.ndarray]] = {}
    db_subjects: Dict[str, List[str]] = {}
    perfect_peak_folds = 0
    if not subject_labels:
        raise ValueError("Cannot audit an empty Composite cohort.")

    for sub, y_true in sorted(subject_labels.items()):
        y_true = np.asarray(y_true)
        if y_true.ndim != 1 or not len(y_true):
            raise ValueError("Each subject must have a nonempty 1D label vector.")
        db_subjects.setdefault(subject_db[sub], []).append(sub)
        traj = subject_epoch_logits[sub]  # (E, N_sub, 3)
        b_log = subject_blind_logits[sub]  # (N_sub, 3)

        blind_cms[sub] = [confusion_matrix_3c(y_true, b_log.argmax(axis=-1))]
        final_cms[sub] = [confusion_matrix_3c(y_true, traj[-1].argmax(axis=-1))]

        epoch_predictions = traj.argmax(axis=-1)
        correct_counts = np.count_nonzero(epoch_predictions == y_true, axis=1)
        best_epoch = int(np.argmax(correct_counts))  # First tied epoch.
        peak_cms[sub] = [confusion_matrix_3c(y_true, epoch_predictions[best_epoch])]
        perfect_peak_folds += int(correct_counts[best_epoch] == len(y_true))

    m_blind = metrics_from_confusion(sum(v[0] for v in blind_cms.values()))
    m_final = metrics_from_confusion(sum(v[0] for v in final_cms.values()))
    m_peak = metrics_from_confusion(sum(v[0] for v in peak_cms.values()))
    if m_blind is None or m_final is None or m_peak is None:
        raise ValueError("Missing reference class in pooled Composite. Three-class metrics are undefined.")

    boot = paired_subject_cluster_bootstrap_ci(
        subject_cms_a=peak_cms,
        subject_cms_b=blind_cms,
        db_subjects=db_subjects,
        pooling_mode="composite_pooled",
        draws=bootstrap_draws,
        seed=bootstrap_seed,
    )

    per_db = {}
    for db, subs in sorted(db_subjects.items()):
        mb_db = metrics_from_confusion(sum(blind_cms[s][0] for s in subs))
        mp_db = metrics_from_confusion(sum(peak_cms[s][0] for s in subs))
        if mb_db is not None and mp_db is not None:
            per_db[db] = {
                "blind_uar": mb_db["uar"],
                "blind_uf1": mb_db["uf1"],
                "peak_uar": mp_db["uar"],
                "peak_uf1": mp_db["uf1"],
                "gap_uar_pp": mp_db["uar"] - mb_db["uar"],
                "gap_uf1_pp": mp_db["uf1"] - mb_db["uf1"],
            }
        else:
            per_db[db] = {"blind_uar": None, "blind_uf1": None, "peak_uar": None,
                          "peak_uf1": None, "gap_uar_pp": None, "gap_uf1_pp": None}

    return {
        "num_subjects": len(subject_labels),
        "perfect_100pct_peak_folds": perfect_peak_folds,
        "blind_window": m_blind,
        "unaveraged_final_epoch": m_final,
        "per_subject_peak": m_peak,
        "protocol_gap_uar_pp": m_peak["uar"] - m_blind["uar"],
        "protocol_gap_uf1_pp": m_peak["uf1"] - m_blind["uf1"],
        "subject_bootstrap_95ci": boot,
        "per_database": per_db,
    }
