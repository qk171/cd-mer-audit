#!/usr/bin/env python3
"""Score a complete prediction batch using a separate final ground-truth CSV."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mer_audit.evaluation.sealed import model_scores, read_sealed
from mer_audit.evaluation.stats_and_audit import paired_seed_student_t_ci, paired_subject_cluster_bootstrap_ci
from mer_audit.training.protocol_io import check, digest, new_dir, read_labels, write_json


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--labels', type=Path, required=True, help='Exactly one event_id,label_3c row for each held-out event.')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--reference-model', help='Compute unadjusted paired contrasts: reference minus each other model.')
    args = p.parse_args()
    plan, folds, preds, _ = read_sealed(args.run_dir)
    ref = args.reference_model
    check(not ref or ref in plan['models'] and len(plan['models']) > 1, 'Reference needs another model in the same sealed run.')
    truth = read_labels(args.labels, [eid for _, ids in folds.values() for eid in ids])
    rows, contrasts, scores, cms = [], [], {}, {}
    for name in plan['models']:
        new, scores[name], cms[name], strata = model_scores(name, plan, folds, preds, truth)
        rows.extend(new)
    if ref:
        for other in plan['models']:
            if ref == other:
                continue
            boot = paired_subject_cluster_bootstrap_ci(subject_cms_a=cms[ref], subject_cms_b=cms[other], db_subjects=strata,
                pooling_mode='composite_pooled' if plan['protocol'] == 'composite' else 'lodo_equal_db')
            for metric in ('uar', 'uf1'):
                diffs = np.array([a[metric] - b[metric] for a, b in zip(scores[ref], scores[other], strict=True)])
                mean, lo, hi, pval = paired_seed_student_t_ci(diffs)
                blo, bhi = boot[metric + '_ci_pp']
                contrasts.append({'reference': ref, 'comparator': other, 'metric': metric, 'n_seeds': len(diffs),
                    'mean_diff_pp': mean, 'seed_t95_low_pp': lo, 'seed_t95_high_pp': hi, 'p_two_sided': pval,
                    'subject_boot95_low_pp': blo, 'subject_boot95_high_pp': bhi,
                    'bootstrap_valid_draws': boot['valid_draws'], 'bootstrap_undefined_draws': boot['undefined_draws']})
    new_dir(args.out_dir)
    write_csv(args.out_dir / 'RESULTS.csv', rows)
    if contrasts:
        write_csv(args.out_dir / 'PAIRED_CONTRASTS.csv', contrasts)
    write_json(args.out_dir / 'scoring.json', {'predictions_manifest_sha256': digest(args.run_dir / 'predictions.json'),
               'labels_sha256': digest(args.labels), 'n_events': len(truth), 'n_seeds': len(plan['seeds']),
               'intervals': 'Unadjusted percentile whole-subject and paired Student-t intervals. Undefined estimates are empty CSV fields.'})
    print(f'Wrote {len(rows)} score rows to {args.out_dir}.')


if __name__ == '__main__':
    main()

