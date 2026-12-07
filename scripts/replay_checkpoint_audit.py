#!/usr/bin/env python3
"""Replay Composite checkpoint choices (full trajectory and matched candidate budgets K)
from sealed predictions, without a model or raw clips.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

PAPER_EPOCHS = {'mroi_pyr_l': 200, 'symflow_3f': 60, 'refflow_9f': 60,
                'featref': 100, 'htnet': 100, 'amnet_of': 100, 'dvaw_mc': 100}
PAPER_DISPLAY = {'mroi_pyr_l': 'MROI-Pyr-L', 'symflow_3f': 'SymFlow-3F', 'refflow_9f': 'RefFlow-9F',
                 'featref': 'FeatRef', 'htnet': 'HTNet', 'amnet_of': 'AMNet-OF', 'dvaw_mc': 'DVAW-MC'}
PAPER_BUDGETS = (1, 2, 5, 10, 15, 20, 30, 60, 100, 200)
PAPER_DBS = {'casme2': (24, 145), 'samm': (28, 133), 'smic_hs': (16, 164)}
METHODS = ('blind', 'final', 'peak')
METRICS = ('UAR', 'UF1')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pairs_unique(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, 'Duplicate JSON key: ' + k)
        result[k] = v
    return result


def bound(root, ref):
    require(isinstance(ref, dict) and set(ref) == {'path', 'sha256'}, 'Expected a relative path and its SHA-256.')
    rel = Path(ref['path'])
    require(not rel.is_absolute() and '..' not in rel.parts, 'Use relative paths inside the manifest directory.')
    path = (root / rel).resolve()
    require(path.is_relative_to(root), 'Artifact outside manifest directory.')
    raw = path.read_bytes()
    require(sha(raw) == ref['sha256'], f'SHA-256 mismatch: {rel}')
    return raw, path


def csv_data(raw, keys):
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''))
    require(reader.fieldnames == list(keys), 'Unexpected CSV header; expected ' + ','.join(keys))
    data = {}
    for row in reader:
        require(None not in row and all(isinstance(row[k], str) and row[k] and row[k] == row[k].strip() for k in keys), 'Malformed CSV row.')
        eid = row['event_id']
        require(eid not in data, 'Duplicate event ID: ' + eid)
        data[eid] = tuple(row[k] for k in keys[1:])
    require(data, 'Empty CSV.')
    return data


def logits(array, shape):
    require(array.shape == shape and array.dtype.kind == 'f' and np.isfinite(array).all(), 'Invalid shape, dtype or non-finite logits.')
    # Match the frozen scorer's cast before argmax.
    array = array.astype(np.float32, copy=False)
    require(np.isfinite(array).all(), 'Non-finite float32 logits.')
    return array


def permutation(ids, expected):
    require(ids.ndim == 1 and ids.dtype.kind in 'SU', 'Expected a vector of string IDs.')
    ids = [v.decode('utf-8') if isinstance(v, bytes) else v for v in ids.tolist()]
    require(len(ids) == len(expected) and len(set(ids)) == len(ids) and set(ids) == set(expected), 'Unknown, duplicate or missing fold event ID.')
    pos = {eid: i for i, eid in enumerate(ids)}
    return [pos[eid] for eid in expected]


def archive(raw, expected, E, side=None):
    n = len(expected)
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        keys = set(z.files)
        if side:
            require(keys == {'event_id', 'logits'}, 'Split archive must contain only event_id and logits.')
            order = permutation(z['event_id'], expected)
            shape = (n, 3) if side == 'blind' else (E, n, 3)
            return logits(z['logits'], shape).argmax(axis=-1).take(order, axis=-1).astype(np.int8)
        if {'opaque_ids', 'blind_window_logits', 'epoch_logits'} <= keys:
            id_key, blind_key = 'opaque_ids', 'blind_window_logits'
        elif {'ids', 'fixed_logits', 'epoch_logits'} <= keys:
            id_key, blind_key = 'ids', 'fixed_logits'
        else:
            raise ValueError('Unrecognized archive or missing blind weight-average logits.')
        require(keys <= {id_key, blind_key, 'epoch_logits', 'unaveraged_final_logits', 'epochs'}, 'Unexpected combined archive keys.')
        order = permutation(z[id_key], expected)
        ep = logits(z['epoch_logits'], (E, n, 3))
        bl = logits(z[blind_key], (n, 3))
        if 'epochs' in keys:
            nums = z['epochs']
            require(nums.dtype.kind in 'iu' and np.array_equal(nums, np.arange(1, E + 1)), 'Epoch vector must be 1..E in chronological order.')
        if 'unaveraged_final_logits' in keys:
            last = logits(z['unaveraged_final_logits'], (n, 3))
            require(np.allclose(last, ep[-1], atol=1e-5, rtol=1e-5) and np.array_equal(last.argmax(1), ep[-1].argmax(1)), 'Stored final logits disagree with the last epoch.')
        return bl.argmax(1)[order].astype(np.int8), ep.argmax(2)[:, order].astype(np.int8)


def load_inventory(path, paper, pinned=None):
    root = path.resolve().parent
    raw = path.read_bytes(); digest = sha(raw)
    require(pinned is None or digest == pinned, 'Manifest SHA-256 mismatch.')
    m = json.loads(raw, object_pairs_hook=pairs_unique)
    require(set(m) == {'version', 'cohort', 'models', 'folds'} and type(m['version']) is int and m['version'] == 1, 'Unsupported inventory format.')
    cohort_raw, _ = bound(root, m['cohort'])
    cohort = csv_data(cohort_raw, ('event_id', 'dataset', 'subject_id'))
    groups = {}
    for eid, key in sorted(cohort.items()):
        groups.setdefault(key, []).append(eid)
    specs = m['models']
    require(isinstance(specs, dict) and specs, 'Empty model inventory.')
    for model, spec in specs.items():
        require(model and isinstance(spec, dict) and set(spec) == {'seeds', 'epochs'} and type(spec['epochs']) is int and spec['epochs'] > 0, 'Invalid model declaration.')
        seeds = spec['seeds']
        require(isinstance(seeds, list) and seeds and all(type(i) is int and i >= 0 for i in seeds) and len(set(seeds)) == len(seeds), 'Invalid or duplicate seeds.')
    if paper:
        require(set(specs) == set(PAPER_EPOCHS), 'Paper profile requires all seven named architectures.')
        for model, e in PAPER_EPOCHS.items():
            require(specs[model]['epochs'] == e and sorted(specs[model]['seeds']) == ([2031] if model == 'mroi_pyr_l' else [2031, 2032, 2033]), 'Paper schedule mismatch for ' + model)
        counts = {d: (sum(db == d for db, s in groups), sum(v[0] == d for v in cohort.values())) for d, _ in groups}
        require(counts == PAPER_DBS, 'Paper cohort must contain 442 events and the published per-database subject/event counts.')
    expected = {(name, seed, db, sub) for name, spec in specs.items() for seed in spec['seeds'] for db, sub in groups}
    cells, used = {}, set()
    for row in m['folds']:
        core = {'model', 'seed', 'dataset', 'subject_id'}
        require(set(row) in (core | {'archive'}, core | {'blind', 'trajectory'}), 'Unsupported fold row schema.')
        key = row['model'], row['seed'], row['dataset'], row['subject_id']
        require(type(key[1]) is int and key in expected and key not in cells, 'Unknown or duplicate model/seed/fold.')
        def get(k):
            data, p = bound(root, row[k]); require(p not in used, 'One file is reused in multiple roles or folds.'); used.add(p); return data
        ids, e = groups[key[2:]], specs[key[0]]['epochs']
        if 'archive' in row:
            cells[key] = archive(get('archive'), ids, e)
        else:
            cells[key] = (archive(get('blind'), ids, e, 'blind'), archive(get('trajectory'), ids, e, 'trajectory'))
    require(cells.keys() == expected, 'Incomplete model x seed x subject inventory.')
    return specs, cohort, groups, cells, digest


def budget_indices(total_epochs, k):
    """Right-anchored evenly spaced 0-based epoch indices: ceil(j * E / K) - 1 for j=1..K."""
    require(1 <= k <= total_epochs, f'Invalid candidate budget K={k} for E={total_epochs}.')
    return np.array([math.ceil(j * total_epochs / k) - 1 for j in range(1, k + 1)], dtype=int)


def model_budgets(total_epochs, budgets=None):
    base = PAPER_BUDGETS if budgets is None else budgets
    ks = sorted({k for k in base if 1 <= k <= total_epochs} | {1, total_epochs})
    return ks


def confusion(y, pred):
    return np.bincount(3 * y.astype(int) + pred, minlength=9).reshape(3, 3)


def measures(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    support = cm.sum(-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        # No forced zeros for absent truth classes; an undefined draw is not redrawn.
        values = np.stack([(tp / support).mean(-1), (2 * tp / (support + cm.sum(-2))).mean(-1)], axis=-1) * 100.
    return np.where((support > 0).all(-1)[..., None], values, np.nan)


def draw_weights(subjects, draws=10000):
    """Historic RNG order: each complete draw, then sorted databases, then sorted subjects."""
    rng = np.random.Generator(np.random.PCG64(2025))
    by_db = [[i for i, (d, _) in enumerate(subjects) if d == db] for db in sorted({s[0] for s in subjects})]
    weights = np.zeros((draws, len(subjects)), dtype=np.int32)
    for draw in weights:
        for db in by_db:
            ix = rng.integers(0, len(db), size=len(db))
            draw[db] = np.bincount(ix, minlength=len(db))
    return weights


def subject_ci(weights, cubes, a=2, b=0):
    # [subject, seed, convention, 3, 3]; same resample for every model, seed and convention.
    diffs = []
    for i in range(0, len(weights), 128):
        w = weights[i:i + 128]
        cm = (w @ cubes.reshape(len(cubes), -1)).reshape(len(w), *cubes.shape[1:])
        scores = measures(cm)
        delta = (scores[:, :, a, :].mean(1) - scores[:, :, b, :].mean(1))
        diffs.extend(delta[np.isfinite(delta).all(1)])
    if not diffs:
        return [[None, None], [None, None]], 0
    return np.percentile(diffs, [2.5, 97.5], axis=0).T.tolist(), len(diffs)


def mean_sd(x):
    return float(np.mean(x)), (float(np.std(x, ddof=1)) if len(x) > 1 else None)


def seed_ci(x):
    avg, sd = mean_sd(x)
    if sd is None:
        return (None, None)
    half = float(student_t.ppf(.975, len(x) - 1)) * sd / np.sqrt(len(x))
    return float(avg - half), float(avg + half)


def score_indices(name, seeds, subjects, groups, cells, labels, idx):
    cubes = np.empty((len(subjects), len(seeds), 3, 3, 3), dtype=np.int64)
    perfect = np.zeros(len(seeds), dtype=int)
    for si, key in enumerate(subjects):
        y = np.array([labels[e] for e in groups[key]], dtype=int)
        for j, seed in enumerate(seeds):
            blind, history = cells[(name, seed) + key]
            subset = history[idx]
            n_ok = (subset == y).sum(1)
            peak = int(np.argmax(n_ok))
            perfect[j] += int(n_ok[peak] == len(y))
            cubes[si, j] = [confusion(y, pred) for pred in (blind, history[-1], subset[peak])]
    pooled = measures(cubes.sum(0))  # [seed, convention, metric]
    require(np.isfinite(pooled).all(), 'A ground-truth class is absent from the pooled cohort.')
    return cubes, pooled, perfect


def analyze(specs, groups, cells, labels, draws=10000, budgets=None):
    subjects = sorted(groups)
    dbs = sorted({db for db, sub in subjects})
    weights = draw_weights(subjects, draws)
    tables = {k: [] for k in ('summary', 'per_seed', 'per_database', 'by_budget')}
    for name, spec in specs.items():
        display = PAPER_DISPLAY.get(name, name)
        seeds = sorted(spec['seeds'])
        total_epochs = spec['epochs']
        cubes, pooled, perfect = score_indices(name, seeds, subjects, groups, cells, labels, np.arange(total_epochs, dtype=int))
        ci, valid = subject_ci(weights, cubes, 2, 0)
        for j, metric in enumerate(METRICS):
            delta = pooled[:, 2, j] - pooled[:, 0, j]
            row = {'model': display, 'metric': metric, 'n_seeds': len(seeds)}
            for i, convention in enumerate(METHODS):
                row[convention + '_mean'], row[convention + '_sd'] = mean_sd(pooled[:, i, j])
            row['gap_mean_pp'] = float(delta.mean())
            row['gap_seed95_low_pp'], row['gap_seed95_high_pp'] = seed_ci(delta)
            row['gap_subject95_low_pp'], row['gap_subject95_high_pp'] = ci[j]
            row['perfect_folds_mean'], row['perfect_folds_sd'] = mean_sd(perfect)
            row['n_folds'], row['bootstrap_valid'], row['bootstrap_draws'] = len(subjects), valid, draws
            tables['summary'].append(row)
            for si, seed in enumerate(seeds):
                tables['per_seed'].append({'model': display, 'seed': seed, 'metric': metric, **dict(zip(METHODS, pooled[si, :, j])),
                                           'gap_pp': float(delta[si]), 'perfect_folds': int(perfect[si])})
        for db in dbs:
            local = measures(cubes[[i for i, (d, _) in enumerate(subjects) if d == db]].sum(0))
            require(np.isfinite(local).all(), f'A ground-truth class is absent in {db}; per-database scores are undefined.')
            for j, metric in enumerate(METRICS):
                row = {'model': display, 'dataset': db, 'metric': metric, 'n_seeds': len(seeds)}
                for i, convention in enumerate(METHODS):
                    row[convention + '_mean'], row[convention + '_sd'] = mean_sd(local[:, i, j])
                row['gap_mean_pp'], row['gap_sd_pp'] = mean_sd(local[:, 2, j] - local[:, 0, j])
                tables['per_database'].append(row)
        for k in model_budgets(total_epochs, budgets):
            idx = budget_indices(total_epochs, k)
            bcubes, bpooled, bperf = score_indices(name, seeds, subjects, groups, cells, labels, idx)
            ci_blind, valid_b = subject_ci(weights, bcubes, 2, 0)
            ci_final, valid_f = subject_ci(weights, bcubes, 2, 1)
            pf_m, pf_sd = mean_sd(bperf)
            for j, metric in enumerate(METRICS):
                gb = bpooled[:, 2, j] - bpooled[:, 0, j]
                gf = bpooled[:, 2, j] - bpooled[:, 1, j]
                brow = {
                    'model': display, 'total_epochs': total_epochs, 'candidate_k': k,
                    'seeds': ';'.join(str(s) for s in seeds), 'metric': metric,
                }
                for i, convention in enumerate(METHODS):
                    brow[convention + '_mean'], brow[convention + '_sd'] = mean_sd(bpooled[:, i, j])
                brow['gap_vs_blind_mean_pp'], brow['gap_vs_blind_sd_pp'] = mean_sd(gb)
                brow['gap_vs_blind_seed95_low_pp'], brow['gap_vs_blind_seed95_high_pp'] = seed_ci(gb)
                brow['gap_vs_blind_subject95_low_pp'], brow['gap_vs_blind_subject95_high_pp'] = ci_blind[j]
                brow['gap_vs_final_mean_pp'], brow['gap_vs_final_sd_pp'] = mean_sd(gf)
                brow['gap_vs_final_seed95_low_pp'], brow['gap_vs_final_seed95_high_pp'] = seed_ci(gf)
                brow['gap_vs_final_subject95_low_pp'], brow['gap_vs_final_subject95_high_pp'] = ci_final[j]
                brow['perfect_folds_mean'], brow['perfect_folds_sd'] = pf_m, pf_sd
                brow['bootstrap_valid_blind'], brow['bootstrap_valid_final'] = valid_b, valid_f
                tables['by_budget'].append(brow)
    return tables


def replay(manifest, truth, out_dir, profile='paper', pinned=None):
    specs, cohort, groups, cells, inventory_sha = load_inventory(manifest, profile == 'paper', pinned)
    # All prediction digests, shapes, cohort identities and inventory completeness are checked before truth is opened.
    payload = truth.read_bytes(); rows = csv_data(payload, ('event_id', 'label_3c'))
    require(cohort.keys() == rows.keys() and all(t in {('0',), ('1',), ('2',)} for t in rows.values()), 'Invalid label or mismatched truth event IDs.')
    labels = {k: int(v[0]) for k, v in rows.items()}
    tables = analyze(specs, groups, cells, labels)
    out_dir.mkdir(parents=True, exist_ok=False)
    for name, records in tables.items():
        with (out_dir / (name + '.csv')).open('x', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    receipt = {'profile': profile, 'manifest_sha256': inventory_sha, 'independently_pinned_manifest': pinned is not None,
               'truth_sha256': sha(payload), 'n_events': len(cohort), 'n_subjects': len(groups), 'n_model_seed_folds': len(cells),
               'bootstrap_draws': 10000, 'bootstrap_seed': 2025,
               'peak': 'Earliest epoch maximizing held-out correct count; retrospective only.',
               'budget_grid': 'Right-anchored ceil(j*E/K) for j=1..K over K in {1,2,5,10,15,20,30,60,100,200} with K<=E.',
               'output_sha256': {name + '.csv': sha((out_dir / (name + '.csv')).read_bytes()) for name in tables}}
    (out_dir / 'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True, type=Path); p.add_argument('--truth', required=True, type=Path)
    p.add_argument('--out-dir', required=True, type=Path); p.add_argument('--manifest-sha256', help='Independent, previously recorded digest of the inventory.')
    p.add_argument('--profile', choices=('paper', 'custom'), default='paper', help='The default requires the complete published model/seed/cohort schedule.')
    a = p.parse_args(); receipt = replay(a.manifest, a.truth, a.out_dir, a.profile, a.manifest_sha256)
    print(f"Checked {receipt['n_model_seed_folds']} model-seed folds. Aggregates: {a.out_dir}")


if __name__ == '__main__':
    main()
