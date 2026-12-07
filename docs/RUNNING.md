# Running the two compact baselines

Run these commands from the repository root after following [data preparation](DATA_PREPARATION.md). The following example uses both compact models in **one LODO run**, so predictions for both are sealed before any scoring. The five seeds are the paper's confirmation seeds. Use unoccupied output directories; keep all generated files private. Commands are shown on one line so they also work in PowerShell.

## 1. Extract and prepare features without labels

```sh
python scripts/extract_features.py --manifest private/events.json --frames-root private/frames --mode symflow_3f --output private/sym.npz
python scripts/extract_features.py --manifest private/events.json --frames-root private/frames --mode refflow_9f --output private/ref.npz
python scripts/run_benchmark.py prepare --features symflow_3f=private/sym.npz refflow_9f=private/ref.npz --out-dir private/stores
python scripts/run_benchmark.py splits --protocol lodo --features symflow_3f=private/stores/symflow_3f refflow_9f=private/stores/refflow_9f --out-dir private/splits/lodo
```

Each representation must cover the same event IDs and assign those events to the same subjects and corpora; archive row order may differ. `prepare` is a separate unlabeled conversion to one file per event. After that, neither training nor inference opens the combined NPZ. The trainer reads only the source feature files for the current fold. When an event is held out, its feature file is first needed for that fold during prediction.

## 2. Supply fold-specific source labels

For each JSON file in `private/splits/lodo/`, a data custodian creates a CSV under `private/source_labels/lodo/` with the supplied `source_label_file` name. Include *exactly* its `source_ids`. The three LODO names are `casme2.csv`, `samm.csv` and `smic_hs.csv`. For example, `casme2.csv` contains only SAMM and SMIC-HS source rows. The score file `private/lodo_truth.csv` is separate and contains one row per scored event across the three held-out folds. Do not pass it to training or prediction.

## 3. Fit all checkpoints, predict, then score

```sh
python scripts/run_benchmark.py train --protocol lodo --features symflow_3f=private/stores/symflow_3f refflow_9f=private/stores/refflow_9f --source-labels private/source_labels/lodo --seeds 2031 2032 2033 2034 2035 --out-dir runs/lodo
python scripts/run_benchmark.py predict --features symflow_3f=private/stores/symflow_3f refflow_9f=private/stores/refflow_9f --out-dir runs/lodo
python scripts/evaluate_sealed_predictions.py --run-dir runs/lodo --labels private/lodo_truth.csv --reference-model refflow_9f --out-dir reports/lodo
```

The train and predict commands default to CUDA; add `--device cpu` to **both** for CPU execution. Training uses source labels, 60 epochs, and the mean of epochs 51–60. Prediction verifies the training manifest and produces a manifest for the complete prediction batch. Scoring checks the batch and each fold's event IDs before reading truth. Keep the run directory (including checkpoints and both manifests) intact through scoring. `RESULTS.csv` contains scores by seed and target. Optional paired contrasts are reference minus comparator, in percentage points. Joining outputs from independent runs does not produce a jointly sealed comparison.

Training and prediction initialize the same PyTorch seed and cuDNN settings for each model and fold. Both disable TF32 and use deterministic cuDNN selection. Use the same device and software for both stages. A custom `--sym-mask` must be a nonempty, horizontally symmetric 112 × 112 integer or Boolean array containing only 0 and 1.

If prediction stops after writing some cells, keep the sealed training run and repeat prediction with `--retry-to` pointing to an unused directory outside that run. For the LODO example:

```sh
python scripts/run_benchmark.py predict --features symflow_3f=private/stores/symflow_3f refflow_9f=private/stores/refflow_9f --out-dir runs/lodo --retry-to runs/lodo-retry
python scripts/evaluate_sealed_predictions.py --run-dir runs/lodo-retry --labels private/lodo_truth.csv --reference-model refflow_9f --out-dir reports/lodo-retry
```

The retry verifies the training manifest, copies the plan, checkpoints and training manifest to the new directory, verifies the copies, and regenerates the **entire** prediction batch from those weights. Allow disk space for a second copy of the checkpoints and the full prediction batch. The original partial predictions stay in their original directory. Run the scoring command after the retry reports `Sealed predictions`. A previously completed prediction batch can be scored directly from its original directory.

## External MMEW and Composite LOSO

For MMEW, include all four corpora, use `--protocol mmew` in the split and training commands, and give the run its own directories. The single source-label file is `mmew.csv`, containing events from the three core corpora; the separate scoring CSV contains only MMEW events. For Composite LOSO, use `--protocol composite`. The generated source filenames use the corpus and the hex-encoded UTF-8 subject ID, so subjects with the same local identifier in two corpora stay separate. Use the generated names rather than reconstructing them by hand.

For a matched-trajectory retrospective audit, add `--record-trajectories` to a **Composite** training run before any fitting. This stores 60 source checkpoints for each model, seed and fold and requires more disk space. Use `predict` as above for that run, then, for example:

```sh
python scripts/audit_checkpoint_protocol.py --run-dir runs/composite --labels private/core_truth.csv --model refflow_9f --seed 2031 --output reports/composite_audit.json
```

The peak uses held-out labels and is never an estimate of prospective accuracy. These scripts allow a researcher with suitable private inputs to repeat the procedure. Differences in landmarks, corpus releases, event ordering, software, or hardware can change the results; the aggregate tables document the historical experiments.

The per-seed checkpoint audit chooses the earliest epoch among those with the largest number of correct predictions for each participant. For a custom cohort missing a reference class within one database, its three-class per-database entries are `null`. A pooled Composite audit requires all three reference classes across the cohort.
