# Checkpoint Selection and Optical Flow Preprocessing in Cross-Subject and Cross-Database Micro-Expression Recognition

Research companion for the manuscript by Zhenwei Cao, Yonghua Lu, Tianxing Xiao, Xinyu Di and Weiguo Zhou. It includes the seven-model checkpoint audit (with matched candidate-budget $K$ scaling), seed-level aggregate results, four comparator adapters, two geometric masks, and reference implementations of SymFlow-3F and RefFlow-9F. The models classify **already segmented events**. RefFlow-9F uses onset and offset but does not require an apex annotation.

| What you want to do | What is included | Needs licensed data? |
| --- | --- | --- |
| Verify the distributed files | SHA-256 for the release code, documentation, configuration, masks and aggregate results (`SHA256SUMS`) | No |
| Check the seed-based columns of Table III | Recompute the blind, final and peak model means and sample SDs, paired gaps, seed intervals, and perfect-fold summaries | No |
| Replay Table III & Figure 2(A)/(B) from sealed predictions | [Replay script and file specification](docs/CHECKPOINT_REPLAY.md) recomputing full-trajectory (`summary.csv`), matched-$K$ (`by_budget.csv`), per-seed, and per-database tables for all seven models | Yes: authorized subject-linked predictions and matching labels |
| Inspect the four published-model comparisons | [Upstream commits, configurations, input adapters, and FeatRef implementation](docs/COMPARATORS.md) | No for synthetic checks; three adapters need separately obtained upstream modules |
| Rebuild the four empirical figures | True-print-scale vector PDFs for Main Figures 2, 4, 5 and Supplementary Figure S-1 directly from public aggregate CSV tables | No |
| Inspect the experiments with eleven pipelines | Published LODO/MMEW summaries, selected per-seed tables, checkpoint audits (full and matched-$K$ budget), paired contrasts and timing | No |
| Train and score the two compact baselines | Reference workflows for three-corpus LODO, external MMEW and pooled-subject Composite LOSO | Yes: frames, geometry and separately managed labels |

The benchmark training CLI supports **SymFlow-3F and RefFlow-9F only**. For the comparator audit, this repository includes our FeatRef implementation and the adapters for HTNet, AMNet-OF and DVAW-MC. The three upstream modules were used without editing their source files; the benchmark-specific changes are in the adapters. The historical training system, macro-AU donor pipeline, trained checkpoints, landmark detector, subject-linked predictions, and upstream comparator sources are not distributed. Main Figures 1 and 3 are synthetic-portrait schematics; Main Figure 6 (single consented CASME II subject) and Supplementary Figure S-2 (de-identified four-corpus motion gallery) are qualitative figures generated locally from licensed inputs and are not bundled or regenerated here. A redraw or checksum match does not independently reproduce a recognition score.

## Start without data

From a repository checkout or the extracted reviewer archive, run the following commands in the directory containing this README. The first two checks use only the Python standard library.

Use Python 3.12 to match the tested environment.

```sh
python scripts/verify_repository.py
python scripts/check_table_iii.py
```

The first command verifies the listed release files and checks the four comparator parameter counts against the pinned adapter configuration. To check a clean directory for extra files before uploading it, run `python -B scripts/verify_repository.py --release`. The second command checks 38 model/seed/metric records against 14 model/metric rows. Per-subject peak choices and bootstrap intervals cannot be inferred from seed means; use the [sealed-prediction replay](docs/CHECKPOINT_REPLAY.md) with authorized event-level inputs for those columns. The separate five-seed LODO/MMEW tables for HTNet, FeatRef, AMNet-OF and DVAW-MC report means and sample SDs; they do not provide individual seed scores for recomputing paired intervals.

To regenerate the four empirical figures (Main Figures 2, 4, 5 and Supplementary Figure S-1) directly from the public aggregate CSVs:

```sh
python -m pip install -r requirements-figures.txt
python scripts/reproduce_paper_figures.py --out-dir figures_reproduced
```

The script uses NumPy, SciPy and Matplotlib and produces true-print-scale (7.16 in) vector PDFs matching the manuscript layouts. Main Figures 1 and 3 are schematic protocol and architecture diagrams created separately; Main Figure 6 and Supplementary Figure S-2 depend on licensed recordings or derived per-event flow arrays and are excluded from this public release.

For feature extraction, protocol tests and architecture checks, use a separate environment. With that environment active:

```sh
python -m pip install -r requirements.txt
python scripts/verify_repository.py --models
python -m unittest discover -s tests -v
```

[Environment notes](docs/ENVIRONMENT.md) record the versions used for the offline checks. No pretrained downloads or GPU are required for the commands above. [Reading the results](docs/RESULTS.md) maps the tables to each figure, explains the units and identifies which scores use held-out labels.

## Reproducing the compact workflow on private data

1. Prepare the unlabeled event manifest described in [data preparation](docs/DATA_PREPARATION.md). Keep authorized recordings and annotations under a private directory outside version control.
2. Follow [the benchmark walkthrough](docs/RUNNING.md) to extract features, write private per-event stores, and generate the fold-specific ID lists. Supply a separate source-label CSV for each fold.
3. Train the whole requested batch, run label-free prediction, and then score the sealed predictions. A retrospective peak audit is a separate command for Composite LOSO. [Protocol and timeline](docs/PROTOCOL_AND_TIMELINE.md) explains what was and was not blind in the original experiments.

## Selected results from the paper

Five confirmation seeds (2031–2035); entries are mean **UAR / UF1 (%)**. LODO weights the three target corpora equally. These rows illustrate the two compact baselines; see the [results guide](docs/RESULTS.md) for all eleven models.

| Model | Trainable parameters | Input per event | 3-corpus LODO | External MMEW |
| --- | ---: | --- | ---: | ---: |
| SymFlow-3F | 93,587 | Onset, apex, offset | 63.60 / 61.56 | 67.31 / 67.50 |
| RefFlow-9F | 89,811 | Nine frames from onset to offset | 64.77 / 63.45 | 70.10 / 68.87 |

## Citation and license

Use [CITATION.cff](CITATION.cff) for author and manuscript details. The [MIT license](LICENSE) covers the project code and geometric masks. Cite the manuscript and the version used when reporting values from the aggregate tables. See [third-party notices](THIRD_PARTY_NOTICES.md) and the [data and intended use statement](ETHICS_AND_LICENSE_NOTICE.md).
