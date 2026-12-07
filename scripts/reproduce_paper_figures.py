#!/usr/bin/env python3
"""Render the four empirical figures (Main Figs. 2, 4, 5 and Supp. Fig. S-1)
at true 1:1 IEEE two-column print width (7.16 in) directly from public aggregate CSV files.
"""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]

plt.rcParams.update({
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'axes.edgecolor': '#334155',
    'axes.linewidth': 0.85,
    'xtick.color': '#1E293B',
    'ytick.color': '#1E293B',
    'text.color': '#0F172A',
})


MODEL_ALIASES = {
    'mroi_pyr_l': 'MROI-Pyr-L', 'mroi-pyr-l': 'MROI-Pyr-L',
    'symflow_3f': 'SymFlow-3F', 'symflow-3f': 'SymFlow-3F',
    'refflow_9f': 'RefFlow-9F', 'refflow-9f': 'RefFlow-9F',
    'featref': 'FeatRef',
    'htnet': 'HTNet',
    'amnet_of': 'AMNet-OF', 'amnet-of': 'AMNet-OF',
    'dvaw_mc': 'DVAW-MC', 'dvaw-mc': 'DVAW-MC',
}


def canonical_model(name: str) -> str:
    cleaned = name.strip()
    return MODEL_ALIASES.get(cleaned.lower(), cleaned)


def canonical_metric(name: str) -> str:
    return name.strip().upper()


def pick_float(row: dict, *keys: str) -> float:
    for key in keys:
        if key in row and row[key] != '':
            return float(row[key])
    raise KeyError(f'Missing required column(s) {keys} in row for {row.get("model")!r}.')


def load_rows(results_dir: Path, filename: str):
    with (results_dir / filename).open('r', encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def load_rows_path(path: Path):
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def load_paper_replay(directory: Path):
    receipt_path = directory / 'receipt.json'
    if not receipt_path.is_file():
        raise ValueError(f'Fig. 2 needs receipt.json from a --profile paper replay in {directory}.')
    receipt = json.loads(receipt_path.read_text(encoding='utf-8-sig'))
    if not isinstance(receipt, dict) or receipt.get('profile') != 'paper':
        raise ValueError('Fig. 2 needs --profile paper. Use the CSV tables for a custom cohort.')

    # Follow the public replay producer's schedule even when this plotter is loaded by file path.
    spec = run_path(str(Path(__file__).with_name('replay_checkpoint_audit.py')))
    n_subjects = sum(s for s, n in spec['PAPER_DBS'].values())
    n_events = sum(n for s, n in spec['PAPER_DBS'].values())
    summary_keys, budget_keys = [], []
    n_folds = 0
    for model, epochs in spec['PAPER_EPOCHS'].items():
        name = spec['PAPER_DISPLAY'][model]
        seeds = (2031,) if model == 'mroi_pyr_l' else (2031, 2032, 2033)
        n_folds += len(seeds) * n_subjects
        for metric in spec['METRICS']:
            summary_keys.append((name, metric, str(n_subjects), str(len(seeds))))
            for k in spec['model_budgets'](epochs):
                budget_keys.append((name, metric, str(epochs), str(k), ';'.join(map(str, seeds))))
    if (receipt.get('n_events'), receipt.get('n_subjects'), receipt.get('n_model_seed_folds')) != (n_events, n_subjects, n_folds):
        raise ValueError(f'Fig. 2 requires {n_events} events, {n_subjects} subjects and {n_folds} model/seed folds.')

    def read_table(filename, columns, expected):
        path = directory / filename
        if not path.is_file():
            raise ValueError(f'Missing Fig. 2 replay table: {path}')
        raw = path.read_bytes()
        hashes = receipt.get('output_sha256')
        if not isinstance(hashes, dict) or hashes.get(filename) != hashlib.sha256(raw).hexdigest():
            raise ValueError(f'Replay SHA-256 mismatch or missing digest for {filename}.')
        rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline='')))
        actual = Counter((canonical_model(row.get('model') or ''), canonical_metric(row.get('metric') or ''),
                          *(row.get(field) for field in columns)) for row in rows)
        wanted = Counter(expected)
        if actual != wanted:
            missing = next(iter(wanted - actual), None)
            extra = next(iter(actual - wanted), None)
            raise ValueError(f'{filename} disagrees with the paper schedule. '
                             f'Missing cell: {missing}. Duplicate or unexpected cell: {extra}.')
        return rows

    return (read_table('summary.csv', ('n_folds', 'n_seeds'), summary_keys),
            read_table('by_budget.csv', ('total_epochs', 'candidate_k', 'seeds'), budget_keys))


def save(fig, out: Path, name: str):
    fig.savefig(out / name, bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def fig2(results_dir: Path, out: Path, replay_dir: Path | None = None):
    """Main Fig. 2: (A) Blind SWA vs. Peak UAR; (B) Matched Candidate-Count K Curve."""
    if replay_dir is not None:
        summary_path = replay_dir / 'summary.csv'
        budget_path = replay_dir / 'by_budget.csv'
        summary_rows, budget_rows = load_paper_replay(replay_dir)
    else:
        summary_path = results_dir / 'checkpoint_audit_current.csv'
        budget_path = results_dir / 'checkpoint_audit_by_budget.csv'
        summary_rows, budget_rows = load_rows_path(summary_path), load_rows_path(budget_path)

    audit_rows = {
        (canonical_model(r['model']), canonical_metric(r['metric'])): r
        for r in summary_rows
    }

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.16, 3.25), gridspec_kw={'width_ratios': [1.02, 1.12]}
    )
    fig.patch.set_facecolor('white')

    model_order = [
        ('MROI-Pyr-L', 'MROI-Pyr-L (1s)'),
        ('SymFlow-3F', 'SymFlow-3F (3s)'),
        ('RefFlow-9F', 'RefFlow-9F (3s)'),
        ('HTNet',      'HTNet (3s)'),
        ('FeatRef',    'FeatRef (3s)'),
        ('AMNet-OF',   'AMNet-OF (3s)'),
        ('DVAW-MC',    'DVAW-MC (3s)'),
    ]
    missing_summary = [m for m, _ in model_order if (m, 'UAR') not in audit_rows]
    if missing_summary:
        plt.close(fig)
        raise ValueError(
            f'Missing Fig. 2(A) UAR summary rows in {summary_path} for model(s): '
            f'{", ".join(missing_summary)}.'
        )
    x1 = np.array([0.0, 1.0, 2.0, 3.25, 4.25, 5.25, 6.25])
    w1 = 0.64

    ax1.axvline(2.625, color='#CBD5E1', lw=0.9, ls='--', zorder=1)
    ax1.text(1.0, 99.3, 'Controlled', ha='center', va='top', fontsize=8.0, color='#475569', style='italic')
    ax1.text(4.75, 99.3, 'Published / Flow Comp.', ha='center', va='top', fontsize=8.0, color='#9A3412', style='italic')

    for i, (mkey, _) in enumerate(model_order):
        r = audit_rows[(mkey, 'UAR')]
        bl = pick_float(r, 'blind_mean_pct', 'blind_mean')
        fn = pick_float(r, 'final_mean_pct', 'final_mean')
        pk = pick_float(r, 'peak_mean_pct', 'peak_mean')
        gp = pk - bl

        col_solid = '#0F766E' if i < 3 else '#2563EB'
        col_hatch = '#CCFBF1' if i < 3 else '#DBEAFE'
        col_edge = '#0F766E' if i < 3 else '#1D4ED8'

        ax1.bar(x1[i], bl, width=w1, color=col_solid, edgecolor='white', lw=0.6, zorder=3)
        ax1.bar(x1[i], gp, bottom=bl, width=w1, color=col_hatch, edgecolor=col_edge,
                lw=0.85, hatch='///', alpha=0.92, zorder=3)
        ax1.scatter(x1[i], fn, marker='s', s=20, facecolor='white', edgecolor='#0F172A', lw=0.85, zorder=5)
        ax1.text(x1[i], bl - 2.2, f'{bl:.1f}', ha='center', va='top', fontsize=7.6, fontweight='bold', color='white', zorder=4)
        ax1.text(x1[i], pk + 1.0, f'+{gp:.1f}', ha='center', va='bottom', fontsize=7.8, fontweight='bold', color=col_edge, zorder=4)

    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in model_order], fontsize=7.6, fontweight='bold', rotation=28, ha='right')
    ax1.set_xlim(-0.62, 6.88)
    ax1.set_ylim(44.0, 114.5)
    ax1.set_yticks([50, 60, 70, 80, 90, 100])
    ax1.tick_params(axis='y', labelsize=8.2)
    ax1.set_ylabel('Composite LOSO UAR (%)', fontsize=8.8, fontweight='bold')
    ax1.set_title('(A) Blind SWA vs. Peak UAR (68 Subjects)', fontsize=9.2, fontweight='bold', pad=6, color='#1E3A5F')
    ax1.grid(axis='y', linestyle=':', alpha=0.35, color='#94A3B8')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.spines['left'].set_bounds(44.0, 100.0)

    leg_a = [
        mpatches.Patch(facecolor='#0F766E', label='Blind SWA (Ctrl)'),
        mpatches.Patch(facecolor='#2563EB', label='Blind SWA (Pub)'),
        mpatches.Patch(facecolor='#E2E8F0', edgecolor='#334155', hatch='///', label='Peak Gap (+pp)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='white', markeredgecolor='#0F172A', markersize=4.8, label='Final Epoch'),
    ]
    ax1.legend(handles=leg_a, loc='upper center', ncol=2, fontsize=7.3, frameon=True,
               facecolor='#F8FAFC', edgecolor='#CBD5E1', columnspacing=0.8, handlelength=1.2, borderpad=0.35, labelspacing=0.25)

    curve_styles = [
        ('MROI-Pyr-L', 'MROI-Pyr-L (E=200)', '#334155', 'o', '-',  1.65),
        ('RefFlow-9F', 'RefFlow-9F (E=60)',  '#0F766E', 's', '-',  1.85),
        ('SymFlow-3F', 'SymFlow-3F (E=60)',  '#2563EB', '^', '-',  1.55),
        ('AMNet-OF',   'AMNet-OF (E=100)',   '#7C3AED', 'D', '-',  1.55),
        ('HTNet',      'HTNet (E=100)',      '#B91C1C', 'v', '-',  1.65),
        ('FeatRef',    'FeatRef (E=100)',    '#EA580C', 'p', '-',  1.50),
        ('DVAW-MC',    'DVAW-MC (E=100)',    '#BE185D', 'X', '--', 1.65),
    ]
    by_model_budget = {}
    for r in budget_rows:
        if canonical_metric(r['metric']) == 'UAR':
            by_model_budget.setdefault(canonical_model(r['model']), []).append(r)
    missing_curves = [m for m, *_ in curve_styles if not by_model_budget.get(m)]
    if missing_curves:
        plt.close(fig)
        raise ValueError(
            f'Missing Fig. 2(B) matched-budget UAR curves in {budget_path} for model(s): '
            f'{", ".join(missing_curves)}.'
        )

    ax2.axvline(10, color='#CBD5E1', lw=0.9, ls=':', zorder=1)
    ax2.axvline(60, color='#64748B', lw=1.05, ls='--', zorder=1)
    ax2.text(60 * 0.90, 0.7, 'Matched\nK = 60', ha='right', va='bottom', fontsize=7.6, fontweight='bold', color='#334155', linespacing=0.95)
    ax2.text(10 * 1.09, 0.7, 'K = 10', ha='left', va='bottom', fontsize=7.5, color='#64748B')

    for mkey, lbl, col, mk, ls, lw in curve_styles:
        sub = sorted(by_model_budget[mkey], key=lambda r: int(r['candidate_k']))
        ks = np.array([int(r['candidate_k']) for r in sub])
        gaps = np.array([pick_float(r, 'gap_vs_final_mean_pp') for r in sub])
        ax2.plot(ks, gaps, color=col, marker=mk, linestyle=ls, linewidth=lw,
                 markersize=4.1, markeredgecolor='white', markeredgewidth=0.45, label=lbl, zorder=4)

    ax2.set_xscale('log')
    ax2.set_xlim(0.88, 250)
    ax2.set_xticks([1, 2, 5, 10, 20, 60, 100, 200])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.tick_params(axis='x', which='minor', bottom=False)
    ax2.tick_params(axis='both', labelsize=8.0)
    ax2.set_ylim(-0.6, 24.4)
    ax2.set_yticks([0, 5, 10, 15, 20])
    ax2.set_xlabel('Matched Candidate Checkpoints K (Log Scale)', fontsize=8.8, fontweight='bold')
    ax2.set_ylabel('Peak Gain vs. Final Epoch ΔUAR (pp)', fontsize=8.8, fontweight='bold')
    ax2.set_title('(B) Selection Inflation vs. Candidate Budget K', fontsize=9.2, fontweight='bold', pad=6, color='#1E3A5F')
    ax2.grid(True, which='major', linestyle=':', alpha=0.35, color='#94A3B8')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['left'].set_bounds(0.0, 20.5)
    ax2.legend(loc='upper left', ncol=2, fontsize=6.85, frameon=True, facecolor='#F8FAFC', edgecolor='#CBD5E1',
               columnspacing=0.60, handlelength=1.40, borderpad=0.32, labelspacing=0.20)

    plt.tight_layout(pad=0.55, w_pad=0.95)
    save(fig, out, 'fig2_oracle_peak_vec.pdf')


def fig4(results_dir: Path, out: Path):
    """Main Fig. 4: Paired Three-Fold LODO Contrasts (ΔUAR and ΔUF1)."""
    combined = load_rows(results_dir, 'additional_paired_lodo.csv')
    for r in load_rows(results_dir, 'paired_contrasts_confirmation.csv'):
        if r['protocol'] == 'phase3' and r['scope'] == 'aggregate' and r['contrast'] in (
            'RefFlow-9F - MROI-Pyr-L',
            'RefFlow-9F - SymFlow-3F',
        ):
            combined.append(dict(r, reference='RefFlow-9F', comparator=r['contrast'].split(' - ')[1]))
    contrasts = {(r['reference'], r['comparator'], r['metric']): r for r in combined}

    comps = [
        ('MROI-Pyr-L', 'MROI-Pyr-L†'),
        ('SymFlow-3F', 'SymFlow-3F'),
        ('Shallow-3S', 'Shallow-3S'),
        ('ResNet-18',  'ResNet-18'),
        ('HTNet',      'HTNet'),
        ('FeatRef',    'FeatRef'),
        ('AMNet-OF',   'AMNet-OF'),
        ('DVAW-MC',    'DVAW-MC'),
    ]
    xc = np.array([0.0, 1.0, 2.0, 3.0, 4.35, 5.35, 6.35, 7.35])
    wc = 0.56

    def fmt1(v: float) -> str:
        r = np.floor(abs(v) * 10.0 + 0.5000001) / 10.0
        return f"{'+' if v >= 0 else '-'}{r:.1f}"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.28), sharey=True)
    fig.patch.set_facecolor('white')

    for ax, metric, title_txt in [
        (ax1, 'UAR', '(A) Paired Three-Fold LODO ΔUAR (pp)'),
        (ax2, 'UF1', '(B) Paired Three-Fold LODO ΔUF1 (pp)'),
    ]:
        ax.axvspan(-0.46, 0.46, color='#FFF7ED', alpha=0.88, zorder=0)
        ax.axhline(0.0, color='#334155', lw=0.95, zorder=2)
        ax.axvline(3.675, color='#CBD5E1', lw=0.9, ls='--', zorder=1)
        ax.text(1.5, 16.5, 'Controlled Baselines', ha='center', va='top', fontsize=7.8, color='#475569', style='italic')
        ax.text(5.85, 16.5, 'Published / Flow Comp.', ha='center', va='top', fontsize=7.8, color='#9A3412', style='italic')

        for i, (ckey, _) in enumerate(comps):
            r = contrasts[('RefFlow-9F', ckey, metric)]
            diff = float(r['mean_diff_pp'])
            slo, shi = float(r['seed_ci_low_pp']), float(r['seed_ci_high_pp'])
            blo, bhi = float(r['subject_ci_low_pp']), float(r['subject_ci_high_pp'])

            both_pos = (slo > 0 and blo > 0)
            both_neg = (shi < 0 and bhi < 0)
            one_pos = ((slo > 0) or (blo > 0)) and not both_pos
            one_neg = ((shi < 0) or (bhi < 0)) and not both_neg
            if both_pos:
                col, star = '#0F766E', '**'
            elif both_neg:
                col, star = '#991B1B', '**'
            elif one_pos:
                col, star = '#2563EB', '*'
            elif one_neg:
                col, star = '#B91C1C', '*'
            else:
                col, star = '#64748B', ''

            x0 = xc[i]
            ax.bar(x0, diff, width=wc, color=col, alpha=0.28, edgecolor=col, lw=0.9, zorder=3)
            ax.plot([x0, x0], [blo, bhi], color=col, lw=1.15, alpha=0.9, zorder=4)
            ax.plot([x0 - 0.14, x0 + 0.14], [blo, blo], color=col, lw=1.05, alpha=0.9, zorder=4)
            ax.plot([x0 - 0.14, x0 + 0.14], [bhi, bhi], color=col, lw=1.05, alpha=0.9, zorder=4)
            ax.plot([x0, x0], [slo, shi], color=col, lw=2.9, zorder=5)
            ax.scatter(x0, diff, marker='o' if metric == 'UAR' else 'D', s=22, color=col, edgecolor='white', lw=0.5, zorder=6)

            if diff >= 0:
                ax.text(x0, max(shi, bhi) + 0.55, f'{fmt1(diff)}{star}', ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=col)
            else:
                ax.text(x0, min(slo, blo) - 0.65, f'{fmt1(diff)}{star}', ha='center', va='top', fontsize=7.6, fontweight='bold', color=col)

        ax.set_xticks(xc)
        ax.set_xticklabels([lbl for _, lbl in comps], fontsize=7.8, fontweight='bold', rotation=30, ha='right')
        ax.set_xlim(-0.60, 7.95)
        ax.set_ylim(-11.2, 17.5)
        ax.set_yticks([-10, -5, 0, 5, 10, 15])
        ax.tick_params(axis='y', labelsize=8.2)
        ax.set_title(title_txt, fontsize=9.1, fontweight='bold', pad=6, color='#1E3A5F')
        ax.grid(axis='y', linestyle=':', alpha=0.35, color='#94A3B8')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    ax1.set_ylabel('RefFlow-9F − Comparator (pp)', fontsize=8.8, fontweight='bold')
    leg_items = [
        mpatches.Patch(facecolor='#0F766E', alpha=0.35, edgecolor='#0F766E', label='** Both CIs > 0'),
        mpatches.Patch(facecolor='#2563EB', alpha=0.35, edgecolor='#2563EB', label='* One CI > 0 (other spans 0)'),
        mpatches.Patch(facecolor='#B91C1C', alpha=0.35, edgecolor='#B91C1C', label='* Seed CI < 0 (subj. spans 0)'),
        mpatches.Patch(facecolor='#64748B', alpha=0.32, edgecolor='#64748B', label='Both CIs span 0'),
        Line2D([0], [0], color='#334155', lw=2.8, label='5-Seed Student-t 95% CI'),
        Line2D([0], [0], color='#334155', lw=1.15, label='Whole-Subject Bootstrap 95% CI'),
    ]
    fig.legend(handles=leg_items, loc='upper center', bbox_to_anchor=(0.51, 1.02),
               ncol=3, fontsize=7.1, frameon=True, facecolor='#F8FAFC', edgecolor='#CBD5E1',
               columnspacing=0.95, handlelength=1.25, borderpad=0.30, labelspacing=0.22)

    plt.tight_layout(rect=[0, 0, 1, 0.89], pad=0.40, w_pad=0.72)
    save(fig, out, 'fig4_paired_contrasts_vec.pdf')


def fig5(results_dir: Path, out: Path):
    """Main Fig. 5: Model Size vs. Five-Seed LODO UF1 & Single-Core CPU Latency."""
    params_map = {r['model']: int(r['parameters']) for r in load_rows(results_dir, 'model_parameters.csv')}
    lodo_by_model = {}
    for fn in ('lodo_5seed_confirmation.csv', 'control_baselines_by_seed.csv'):
        for r in load_rows(results_dir, fn):
            if r['protocol'] == 'phase3' and r['scope'] == 'aggregate':
                lodo_by_model.setdefault(r['model'], []).append(float(r['uf1']))
    lodo_uf1 = {m: float(np.mean(v)) for m, v in lodo_by_model.items()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.20), gridspec_kw={'width_ratios': [1.00, 1.15]})
    fig.patch.set_facecolor('white')

    family_colors = {'ours': '#0F766E', 'pyramid': '#334155', 'cnn': '#D97706'}
    fit_seconds = {r['model']: float(r['median_fit_seconds'])
                   for r in load_rows(results_dir, 'training_cost_lodo.csv')}
    models_p = [
        ('Shallow-3S',          'Shallow-3S',    'cnn',     (6, 0),    'left',   'center'),
        ('RefFlow-9F',          'RefFlow-9F',    'ours',    (0, 7),    'center', 'bottom'),
        ('SymFlow-3F',          'SymFlow-3F',    'ours',    (0, -9),   'center', 'top'),
        ('ResNet-18',           'ResNet-18',     'cnn',     (7, 0),    'left',   'center'),
        ('MROI-Pyr-S (Signed)', 'Pyr-S Signed',  'pyramid', (-4, 8),   'center', 'bottom'),
        ('MROI-Pyr-S (+Macro)', 'Pyr-S +Macro',  'pyramid', (-8, -7),  'right',  'top'),
        ('MROI-Pyr-L',          'Pyr-L',         'pyramid', (4, -10),  'center', 'top'),
    ]
    for mkey, label, fam, (dx, dy), ha, va in models_p:
        p = params_map[mkey]
        u = lodo_uf1[mkey]
        if mkey != 'MROI-Pyr-S (+Macro)':
            scale, unit = (1_000_000, 'M') if p >= 1_000_000 else (1_000, 'K')
            label += f' ({p / scale:.1f}{unit})'
        # The annotation rounds the two-decimal entry in Table IV. The marker uses u.
        printed_uf1 = Decimal(f'{u:.2f}').quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)
        txt = f'{label}\n{printed_uf1}%'
        if fam == 'ours':
            txt += f' | {fit_seconds[mkey]:.1f} s'
        elif mkey in ('MROI-Pyr-S (Signed)', 'MROI-Pyr-L'):
            # The printed label rounds the one-decimal Table VII value half up.
            seconds = Decimal(f'{fit_seconds[mkey]:.1f}').quantize(Decimal('1'), rounding=ROUND_HALF_UP)
            txt += f' | {seconds:,} s'
        col = family_colors[fam]
        ax1.scatter([p], [u], s=72 if fam == 'ours' else 52, color=col, marker='o',
                    edgecolor='#042F2E' if fam == 'ours' else 'white', lw=1.15 if fam == 'ours' else 0.75, zorder=5)
        ax1.annotate(txt, xy=(p, u), xytext=(dx, dy), textcoords='offset points', ha=ha, va=va, fontsize=7.25,
                     fontweight='bold' if fam == 'ours' else 'normal',
                     color='#0F766E' if fam == 'ours' else ('#1E293B' if fam == 'pyramid' else '#92400E'),
                     linespacing=1.02, zorder=6)

    ax1.set_xscale('log')
    ax1.set_xlim(500, 6.5e9)
    ax1.set_ylim(53.4, 67.0)
    ax1.set_yticks([54, 56, 58, 60, 62, 64, 66])
    ax1.tick_params(labelsize=8.0)
    ax1.set_xlabel('Trainable Parameters (Log Scale)', fontsize=8.8, fontweight='bold')
    ax1.set_ylabel('5-Seed LODO Macro UF1 (%)', fontsize=8.8, fontweight='bold')
    ax1.set_title('(A) Model Size vs. Five-Seed LODO UF1', fontsize=9.1, fontweight='bold', pad=6, color='#1E3A5F')
    ax1.grid(True, which='major', linestyle=':', alpha=0.35, color='#94A3B8')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    leg_a = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#0F766E', markeredgecolor='#042F2E', markersize=6.0, label='Compact (Ours)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#334155', markeredgecolor='white', markersize=5.6, label='Multi-ROI Pyramids'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#D97706', markeredgecolor='white', markersize=5.6, label='CNN Controls'),
    ]
    ax1.legend(handles=leg_a, loc='lower left', ncol=1, fontsize=7.2, frameon=True,
               facecolor='#F8FAFC', edgecolor='#CBD5E1', borderpad=0.35, labelspacing=0.22)

    tmap = {(r['corpus'], r['model'], r['workflow']): r for r in load_rows(results_dir, 'preprocessing_timing.csv')}
    cpu_spec = [
        ('samm', 'SymFlow-3F',          'Supplied keyframes',         'SymFlow-3F\n(Keyfr.)',   '#2563EB'),
        ('samm', 'MROI-Pyr',            'Supplied keyframes',         'MROI-Pyr\n(Keyfr.)',     '#64748B'),
        ('samm', 'MROI-Pyr-S (signed)', 'Supplied keyframes',         'Pyr-S Sign\n(Keyfr.)',   '#94A3B8'),
        ('samm', 'RefFlow-9F',          'Raw interval',               'RefFlow-9F\n(Raw Int.)', '#0F766E'),
        ('samm', 'MROI-Pyr',            'Raw interval + apex search', 'Dense Apex\n(Raw Int.)', '#B45309'),
        ('mmew', 'SymFlow-3F',          'Supplied keyframes',         'SymFlow-3F\n(Keyfr.)',   '#2563EB'),
        ('mmew', 'MROI-Pyr',            'Supplied keyframes',         'MROI-Pyr\n(Keyfr.)',     '#64748B'),
        ('mmew', 'RefFlow-9F',          'Raw interval',               'RefFlow-9F\n(Raw Int.)', '#0F766E'),
    ]
    xb = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.35, 6.35, 7.35])
    wb = 0.60
    ax2.axvline(4.675, color='#CBD5E1', lw=0.9, ls='--', zorder=1)
    ax2.text(1.65, 1730, 'SAMM (200 fps)', ha='center', va='top', fontsize=8.0, fontweight='bold', color='#334155')
    ax2.text(6.35, 1730, 'MMEW (90 fps)', ha='center', va='top', fontsize=8.0, fontweight='bold', color='#334155')

    for idx, (corp, mod, wf, lbl, col) in enumerate(cpu_spec):
        r = tmap[(corp, mod, wf)]
        med, p25, p75, p95 = (float(r[k]) for k in ('median_ms', 'p25_ms', 'p75_ms', 'p95_ms'))
        x0 = xb[idx]
        ax2.bar([x0], [med], width=wb, color=col, alpha=0.78, edgecolor=col, lw=0.8, zorder=3)
        ax2.plot([x0, x0], [p25, p95], color='#0F172A', lw=1.15, zorder=4)
        ax2.plot([x0 - 0.14, x0 + 0.14], [p95, p95], color='#0F172A', lw=1.15, zorder=4)
        ax2.plot([x0, x0], [p25, p75], color='#0F172A', lw=3.0, zorder=5)
        ax2.text(x0, p95 + 32, f'{med:,.0f}', ha='center', va='bottom', fontsize=7.6, fontweight='bold',
                 color='#0F766E' if 'RefFlow' in lbl else ('#9A3412' if 'Dense' in lbl else '#1E293B'))

    ax2.set_xticks(xb)
    ax2.set_xticklabels([s[3] for s in cpu_spec], fontsize=7.3, fontweight='bold', rotation=30, ha='right', linespacing=0.95)
    ax2.set_xlim(-0.62, 7.98)
    ax2.set_ylim(0, 2320)
    ax2.set_yticks([0, 300, 600, 900, 1200, 1500])
    ax2.tick_params(axis='y', labelsize=8.0)
    ax2.set_ylabel('Single-Core CPU Latency (ms/event)', fontsize=8.8, fontweight='bold')
    ax2.set_title('(B) Single-Core CPU Preprocessing Latency', fontsize=9.1, fontweight='bold', pad=6, color='#1E3A5F')
    ax2.grid(axis='y', linestyle=':', alpha=0.35, color='#94A3B8')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['left'].set_bounds(0, 1650)

    leg_b = [
        mpatches.Patch(facecolor='#2563EB', alpha=0.78, label='A: SymFlow-3F'),
        mpatches.Patch(facecolor='#64748B', alpha=0.78, label='A: MROI-Pyr'),
        mpatches.Patch(facecolor='#0F766E', alpha=0.78, label='B: RefFlow-9F'),
        mpatches.Patch(facecolor='#B45309', alpha=0.78, label='B: Dense Apex'),
        Line2D([0], [0], color='#0F172A', lw=2.6, label='IQR / P95'),
    ]
    ax2.legend(handles=leg_b, loc='upper center', ncol=2, fontsize=7.0, frameon=True,
               facecolor='#F8FAFC', edgecolor='#CBD5E1', columnspacing=0.75, handlelength=1.2, borderpad=0.35, labelspacing=0.22)

    plt.tight_layout(pad=0.50, w_pad=0.85)
    save(fig, out, 'fig5_efficiency_vec.pdf')


def figS1(results_dir: Path, out: Path):
    """Supplementary Fig. S-1: 28px Bundled-Recipe Interaction & Bidirectional Source Dev."""
    inter_rows = load_rows(results_dir, 'factorial_28px_interaction_seeds2026_2030.csv')
    src_rows = load_rows(results_dir, 'source_ablations.csv')

    groups = ['aggregate', 'casme2', 'smic_hs', 'samm']
    group_labels = ['3-DB Mean\n(5/5 < 0)', 'CASME II\n(n = 145)', 'SMIC-HS\n(n = 164)', 'SAMM\n(n = 133)']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.20), gridspec_kw={'width_ratios': [0.92, 1.25]})
    fig.patch.set_facecolor('white')

    xa = np.arange(len(groups))
    wa = 0.35
    ax1.axhline(0.0, color='#334155', lw=0.95, zorder=2)
    ax1.axvspan(-0.46, 0.46, color='#FFF7ED', alpha=0.85, zorder=0)
    jitter = np.linspace(-0.075, 0.075, 5)

    for idx, g in enumerate(groups):
        obs = [r for r in inter_rows if r['group'] == g]
        for met, col_sig, dot_fc in [('uar', '#B45309', '#FED7AA'), ('uf1', '#9A3412', '#E2E8F0')]:
            vals = np.array([float(r[f'interaction_{met}_pp']) for r in obs])
            m = float(vals.mean())
            half = float(student_t.ppf(0.975, len(vals) - 1) * vals.std(ddof=1) / np.sqrt(len(vals)))
            lo, hi = m - half, m + half
            pos = xa[idx] + (-wa / 2 - 0.015 if met == 'uar' else wa / 2 + 0.015)
            c = col_sig if hi < 0 else ('#64748B' if met == 'uar' else '#94A3B8')
            ax1.bar([pos], [m], width=wa, color=c, alpha=0.78, edgecolor=c, lw=0.85, zorder=3)
            ax1.errorbar([pos], [m], yerr=half, fmt='none', ecolor='#1E293B', elinewidth=1.25, capsize=2.8, zorder=5)
            ax1.scatter(pos + jitter, vals, s=14, color=dot_fc, edgecolor='#334155', lw=0.5, alpha=0.92, zorder=6)
            star = '*' if hi < 0 else ''
            ax1.text(pos, min(lo, float(vals.min())) - 0.85, f'{m:+.1f}{star}', ha='center', va='top', fontsize=7.3, fontweight='bold', color=c)

    ax1.set_xticks(xa)
    ax1.set_xticklabels(group_labels, fontsize=7.6, fontweight='bold')
    ax1.set_xlim(-0.55, 3.55)
    ax1.set_ylim(-19.5, 14.5)
    ax1.set_yticks([-15, -10, -5, 0, 5, 10])
    ax1.tick_params(axis='y', labelsize=8.0)
    ax1.set_ylabel('Interaction I (pp; 95% t CI)', fontsize=8.6, fontweight='bold')
    ax1.set_title('(A) Bundled-Recipe Interaction (2026–2030)', fontsize=9.0, fontweight='bold', pad=6, color='#1E3A5F')
    ax1.grid(axis='y', linestyle=':', alpha=0.35, color='#94A3B8')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    leg_a = [
        mpatches.Patch(facecolor='#B45309', alpha=0.78, label='UAR (* CI < 0)'),
        mpatches.Patch(facecolor='#9A3412', alpha=0.78, label='UF1 (* CI < 0)'),
        mpatches.Patch(facecolor='#64748B', alpha=0.78, label='Spans 0'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#FED7AA', markeredgecolor='#334155', markersize=4.5, label='5 Seeds'),
    ]
    ax1.legend(handles=leg_a, loc='upper right', ncol=2, fontsize=6.9, frameon=True,
               facecolor='#F8FAFC', edgecolor='#CBD5E1', columnspacing=0.65, borderpad=0.32, labelspacing=0.22)

    short_map = {
        'ViT-S/14 frozen patch differences': 'ViT-S/14 Δ',
        'MROI-Pyr-S scratch': 'Pyr-S (28px)',
        'StepFlow-9F (adjacent frames)': 'StepFlow-9F',
        'SymFlow-Base + region attention': 'SymBase +Attn',
        'SymFlow-Base + residual SE': 'SymBase +ResSE',
        'SymFlow-Base': 'SymBase (112px)',
        'SymFlow-Base + macro-AU': 'SymBase +Macro',
        'MROI-Pyr-S + macro-AU': 'Pyr-S +Macro',
        'RefFlow-9F (onset reference)': 'RefFlow-9F',
        'SymFlow-3F': 'SymFlow-3F',
    }
    colors_b = ['#94A3B8', '#94A3B8', '#D97706', '#64748B', '#64748B', '#3B82F6', '#60A5FA', '#475569', '#0F766E', '#1E3A5F']
    xb = np.arange(len(src_rows))
    wb = 0.37
    bi_uar = np.array([float(r['uar_pct']) for r in src_rows])
    bi_uf1 = np.array([float(r['uf1_pct']) for r in src_rows])
    ax2.bar(xb - wb / 2, bi_uar, width=wb, color=colors_b, edgecolor='white', lw=0.5, zorder=3)
    ax2.bar(xb + wb / 2, bi_uf1, width=wb, color=colors_b, alpha=0.52, edgecolor='white', lw=0.5, zorder=3)
    for i, (u, f) in enumerate(zip(bi_uar, bi_uf1)):
        fw = 'bold' if i in (2, 8, 9) else 'normal'
        ct = '#0F766E' if i == 8 else ('#1E3A5F' if i == 9 else ('#B45309' if i == 2 else '#334155'))
        ax2.text(xb[i], max(u, f) + 0.65, f'{u:.1f}', ha='center', va='bottom', fontsize=7.0, fontweight=fw, color=ct)

    ax2.set_xticks(xb)
    ax2.set_xticklabels([short_map.get(r['model'], r['model']) for r in src_rows],
                        fontsize=7.0, fontweight='bold', rotation=34, ha='right', linespacing=0.92)
    ax2.set_xlim(-0.6, len(src_rows) - 0.4)
    ax2.set_ylim(40.0, 77.5)
    ax2.set_yticks([40, 50, 60, 70])
    ax2.tick_params(axis='y', labelsize=8.0)
    ax2.set_ylabel('Bidirectional Mean (%)', fontsize=8.6, fontweight='bold')
    ax2.set_title('(B) Source Development (CASME II ↔ SMIC-HS)', fontsize=9.0, fontweight='bold', pad=6, color='#1E3A5F')
    ax2.grid(axis='y', linestyle=':', alpha=0.35, color='#94A3B8')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    leg_b = [
        mpatches.Patch(facecolor='#1E3A5F', label='UAR (dark, printed)'),
        mpatches.Patch(facecolor='#1E3A5F', alpha=0.52, label='UF1 (light)'),
        mpatches.Patch(facecolor='#D97706', label='StepFlow-9F'),
        mpatches.Patch(facecolor='#0F766E', label='RefFlow-9F'),
    ]
    ax2.legend(handles=leg_b, loc='upper left', ncol=2, fontsize=6.9, frameon=True,
               facecolor='#F8FAFC', edgecolor='#CBD5E1', columnspacing=0.65, borderpad=0.32, labelspacing=0.22)

    plt.tight_layout(pad=0.50, w_pad=0.80)
    save(fig, out, 'figS1_interaction_ablation_vec.pdf')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--replay-dir', type=Path, default=None,
                        help='Render Fig. 2 from a complete --profile paper replay with receipt.json and its two matching CSV tables.')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'figures_reproduced')
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig2(args.results_dir, args.out_dir, replay_dir=args.replay_dir)
    fig4(args.results_dir, args.out_dir)
    fig5(args.results_dir, args.out_dir)
    figS1(args.results_dir, args.out_dir)
    print(f'Rendered Main Figs. 2, 4, 5 and Supp. Fig. S-1 into {args.out_dir}')


if __name__ == '__main__':
    main()
