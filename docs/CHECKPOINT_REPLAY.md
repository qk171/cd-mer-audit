# Replay Figure 2 and Table III from sealed predictions

Use `scripts/replay_checkpoint_audit.py` when you have licensed, subject-level Composite LOSO predictions and a separately held truth table. The replay needs only Python 3.10+, NumPy and SciPy. It does not train a model, read images, or estimate a blind checkpoint from epoch logits. The published CSV aggregates cannot recover individual predictions, peak epochs or bootstrap draws.

## Run

```sh
python scripts/replay_checkpoint_audit.py --manifest private/replay/inventory.json --truth private/truth.csv --out-dir outputs/replay
```

The default `--profile paper` requires the full schedule below. For a different cohort or a subset of models use `--profile custom`; its outputs describe only the supplied cohort. The output directory must be new. If the inventory digest was recorded independently before scoring, pass `--manifest-sha256 HEX` to check it. The receipt records whether that check was requested.

| Model key | Seeds | Epochs in each trajectory | Blind weight-average window |
|---|---|---:|---|
| `mroi_pyr_l` | 2031 | 200 | 181-200 |
| `symflow_3f`, `refflow_9f` | 2031-2033 | 60 | 51-60 |
| `featref`, `htnet`, `amnet_of`, `dvaw_mc` | 2031-2033 | 100 | 91-100 |

The paper profile requires 68 subjects and 442 events: CASME II (24/145), SAMM (28/133), SMIC-HS (16/164). Corpus keys are `casme2`, `samm` and `smic_hs`. The total is 1,292 model/seed/subject folds. Counts alone do not authenticate the identities of the original participants or reproduce the published scores.

## Prepare the private inventory

1. Provide a UTF-8 cohort CSV with exactly `event_id,dataset,subject_id` and one row per event. Use globally unique opaque event IDs. A fold is keyed by the **pair** (database, subject ID); the same local subject ID may occur in different databases. Preserve the historical subject IDs and their spelling for exact bootstrap replay: relabeling subjects can change which individuals a fixed random draw selects.
2. Independently provide UTF-8 truth CSV `event_id,label_3c`, with exactly the same event ID set. Class indices are 0 = Negative, 1 = Positive, 2 = Surprise. The cohort and truth file order may differ. Do not put labels in the prediction inventory or archives.
3. Place the inventory above the cohort and prediction files; all paths in it are relative to that directory. Populate each SHA-256 using its original sealed record, not an unchecked digest recomputed from a replaced file. List one unique file or file pair for every declared model, seed and subject. For example, a single fold row in a custom inventory looks like this (replace digest placeholders with 64 lowercase hexadecimal digits):

```json
{
  "version": 1,
  "cohort": {"path": "cohort.csv", "sha256": "COHORT_DIGEST"},
  "models": {"htnet": {"seeds": [2031], "epochs": 100}},
  "folds": [
    {"model": "htnet", "seed": 2031, "dataset": "samm", "subject_id": "s01",
     "archive": {"path": "logits/htnet-2031-samm-s01.npz", "sha256": "NPZ_DIGEST"}}
  ]
}
```

For the full paper inventory expand the model declarations and fold rows; there are no implicit globs or inferred missing folds. Use the IDs in the saved predictions to match the independent cohort. Neither the historical directory layout nor the original machine's absolute paths are required.

### Accepted archive layouts

| Layout | Keys | How to bind it |
|---|---|---|
| Historical multiseed / published-model archive | `opaque_ids`, `epoch_logits`, `blind_window_logits`; optional `unaveraged_final_logits` | Use one `archive` entry. Historical sidecars identify `predictions_file` and `predictions_sha256`. |
| Early supplemental archive (seed 2031) | `ids`, `epoch_logits`, `fixed_logits`; optional `epochs` | Use one `archive` entry with its preserved prediction digest. Historical B, H2_C, T_ref map to `mroi_pyr_l`, `symflow_3f` and `refflow_9f` respectively. |
| Public compact benchmark trajectory run | Separate `predictions.npz` and `trajectory.npz`, each with `event_id` and `logits` | Replace the fold's `archive` with `blind` and `trajectory`, each a `{"path": ..., "sha256": ...}` object. Copy digests from the sealed run's `predictions.json` file map. |

Blind and optional final logits have shape `(N,3)`. Epoch logits have shape `(E,N,3)`, with **every epoch** in chronological order, starting at 1. If present, `epochs` must equal `1..E`. If absent, chronology is an assertion by the archive producer, not something inferred from logits. Optional final logits must match the last trajectory element within tolerance and have identical argmax labels. Store each clip's three float logits in the class order above. IDs must be one-dimensional strings (UTF-8 bytes or Unicode; no pickles). Each array is independently aligned to the fold's full event ID set. Extra or omitted IDs, duplicate entries, non-finite values, missing models/seeds/folds and digest mismatches all stop replay before reading truth.

## Outcomes and statistical conventions

- For one held-out subject, choose the epoch with the **largest integer count of correct predictions across all of that subject's events**. When several epochs tie, take the earliest, even if another gives better pooled UF1. For tied class logits take the lowest class index, as NumPy argmax does after the historical float32 conversion. For the final model take the last epoch. For blind SWA use the separately saved logits of the weight-averaged model; a terminal logit average is not interchangeable.
- For each seed and each checkpoint convention, sum three-class confusion matrices over all subjects. Compute UAR as the mean class recall and UF1 as the mean class F1, both expressed as percentages. The per-database values use the same procedure within each corpus. The gap is peak minus blind in percentage points; the perfect-fold count counts subjects whose peak predicted every event correctly.
- Average seed metrics with equal weight; report sample SD (denominator `n-1`). The seed interval is the two-sided, unadjusted paired Student-t interval for the gap across seeds (df = 2 for three seeds). Single-seed SD and seed intervals are left empty, not interpreted as zero uncertainty.
- For the second interval, use PCG64 seeded with 2025. For each of 10,000 draws, visit sorted database names and sample as many whole subjects with replacement as originally present in that database, from sorted subject IDs. Use the same draw for blind and peak and all seeds. Pool repeated subjects' confusion counts, calculate each seed's metrics, and subtract the mean blind score from the mean peak score. The interval is the 2.5th to 97.5th percentile of the paired draws. Draws missing a pooled truth class are counted and discarded without redrawing. The original pooled cohort and each original database must have all three classes to report the complete results.

- For the matched candidate-count curves in Main Figure 2(B), evaluate each model across candidate counts $K \in \{1, 2, 5, 10, 15, 20, 30, 60, 100, 200\}$ with $K \le E$ (plus $E$ itself in custom inventories) using right-anchored evenly spaced epochs $\mathcal{E}(K) = \{\lceil jE / K \rceil : j = 1, \dots, K\}$ (1-indexed), so $K = 1$ selects the fixed final epoch $E$ and $K = E$ matches the full trajectory. Apply the exact same per-subject peak rule within $\mathcal{E}(K)$ and compute paired differences against both blind SWA and the fixed final epoch ($K = 1$).

`summary.csv` contains the statistics for Table III and Main Fig. 2(A). `by_budget.csv` contains every matched-$K$ point in Fig. 2(B). `per_database.csv` supplies the recognition scores in Supplementary Table S-III. Runtime and memory come from separate measurements. `per_seed.csv` lists the individual seed scores. The tables use the manuscript's model names and the metric labels `UAR` and `UF1`.

Readers can redraw Main Fig. 2 from the published tables in `results/` without licensed data. To draw the same figure from your own complete paper-profile replay, run:

```sh
python scripts/reproduce_paper_figures.py --replay-dir outputs/replay --out-dir figures_reproduced
```

Figure 2 labels the paper cohort and training schedules. The plotter requires a `paper` receipt with 442 events, 68 subjects and 1,292 model/seed/subject folds. It checks the SHA-256 of `summary.csv` and `by_budget.csv` against `receipt.json`, then verifies that each model has both metric rows, its specified seeds and every candidate count for its training schedule. For a `custom` replay, use its CSV tables with the cohort and schedule you supplied. Matching hashes verify the files against the accompanying receipt. A reader with access to authorized trajectories can check them against an independently recorded inventory digest using `--manifest-sha256`.

The only released outputs from a replay are aggregates: individual labels, predictions, subjects and selected epochs are not written. These checks validate the supplied scoring inputs, not how a checkpoint was trained, whether the inputs predate label release, or whether the upstream weights were actually averaged. Retrospective peaks use held-out labels and are not deployable generalization estimates.

