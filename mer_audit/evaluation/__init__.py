"""Statistical evaluation, paired bootstrap intervals, and Composite trajectory auditing."""

from .stats_and_audit import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CLASS_NAMES,
    audit_composite_trajectories,
    confusion_matrix_3c,
    holm_bonferroni_adjust,
    metrics_from_confusion,
    paired_seed_student_t_ci,
    paired_subject_cluster_bootstrap_ci,
)

__all__ = [
    "CLASS_NAMES",
    "BOOTSTRAP_SEED",
    "BOOTSTRAP_DRAWS",
    "confusion_matrix_3c",
    "metrics_from_confusion",
    "paired_seed_student_t_ci",
    "holm_bonferroni_adjust",
    "paired_subject_cluster_bootstrap_ci",
    "audit_composite_trajectories",
]
