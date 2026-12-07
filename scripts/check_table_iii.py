#!/usr/bin/env python3
"""Recompute the seed-derivable columns of Table III; no external dependencies."""
import csv
import math
from pathlib import Path
from statistics import mean, stdev

RESULTS = Path(__file__).resolve().parents[1] / 'results'
MODELS = ('MROI-Pyr-L', 'SymFlow-3F', 'RefFlow-9F', 'FeatRef', 'HTNet', 'AMNet-OF', 'DVAW-MC')
METRICS = ('UAR', 'UF1')


def keyed(filename, columns):
    with (RESULTS / filename).open(encoding='ascii', newline='') as stream:
        rows = {}
        for row in csv.DictReader(stream):
            key = tuple(row[c] for c in columns)
            if key in rows:
                raise ValueError(f'Duplicate {filename} key: {key}')
            rows[key] = row
        return rows


def main():
    seeds = {m: ('2031',) if m == 'MROI-Pyr-L' else ('2031', '2032', '2033') for m in MODELS}
    scores = keyed('checkpoint_audit_by_seed.csv', ('model', 'metric', 'seed'))
    summary = keyed('checkpoint_audit_current.csv', ('model', 'metric'))
    if set(scores) != {(m, k, s) for m in MODELS for k in METRICS for s in seeds[m]} or set(summary) != {(m, k) for m in MODELS for k in METRICS}:
        raise ValueError('Incomplete or unexpected model, seed or metric inventory')
    print('Model       Metric   Blind   Final    Peak   Gap (pp)')
    for (m, k), published in summary.items():
        if published['seeds'].split(';') != list(seeds[m]):
            raise ValueError(f'Wrong seed declaration for {m}/{k}')
        r = [scores[m, k, s] for s in seeds[m]]
        cols = {c: [float(row[c+'_pct']) for row in r] for c in ('blind', 'final', 'peak')}
        if any(not 0 <= v <= 100 for vv in cols.values() for v in vv):
            raise ValueError(f'Score outside [0,100]: {m}/{k}')
        perfect = [int(row['perfect_folds']) for row in r]
        if any(not 0 <= v <= 68 for v in perfect) or any(scores[m, 'UAR', s]['perfect_folds'] != scores[m, 'UF1', s]['perfect_folds'] for s in seeds[m]):
            raise ValueError(f'Invalid perfect-fold count for {m}')
        multi = len(r) > 1
        gap = [a-b for a, b in zip(cols['peak'], cols['blind'])]
        mu = mean(gap)
        # Analytic 97.5th percentile of Student t(df=2); six rows have exactly three seeds.
        t2 = math.sqrt(2) * .95 / math.sqrt(1-.95**2)
        half = t2 * stdev(gap) / math.sqrt(len(gap)) if multi else None
        derived = {'gap_mean_pp': mu, 'gap_seed_lo_pp': mu-half if multi else None,
                   'gap_seed_hi_pp': mu+half if multi else None, 'perfect_folds_mean': mean(perfect),
                   'perfect_folds_sd': stdev(perfect) if multi else None}
        for c, values in cols.items():
            derived[c+'_mean_pct'] = mean(values)
            derived[c+'_sd_pct'] = stdev(values) if multi else None
        for field, value in derived.items():
            raw = published[field]
            if not (raw == '' if value is None else raw and math.isclose(float(raw), value, rel_tol=0, abs_tol=1e-7)):
                raise ValueError(f'{m}/{k}: {field}: computed {value}, recorded {raw!r}')
        print(f"{m:11} {k:4}  {mean(cols['blind']):6.2f}  {mean(cols['final']):6.2f}  {mean(cols['peak']):6.2f}  {mu:+8.2f}")
    print('Checked 38 seed/metric records against 14 summary rows, including sample SDs and paired seed intervals.')
    print('This aggregate check cannot recover individual peaks or subject-bootstrap intervals.')


if __name__ == '__main__':
    main()
