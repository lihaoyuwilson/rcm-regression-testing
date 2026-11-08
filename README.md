# Relative Centroid Margin (RCM) for Regression-Test Prioritization

Research prototype: **predict regression risk before a class-incremental model update**, using frozen old-model embeddings and incoming-class training data.

**Main example:** CySecBERT CVE→CWE classification, expanding from **25 original** to **47 total** CWE labels (22 incoming) with 5% old-class replay.

## What this repository does

1. Obtain and prepare labeled CVE descriptions with disjoint train/validation/test rows.
2. Fine-tune the original 25-class classifier.
3. **Before any model update:** freeze the original encoder; compute old/incoming training centroids and old-test risk scores.
4. Update the classifier from 25→47 classes, using incoming training examples and randomly selected old-class replay examples.
5. Compare pre-update test priorities with **observed negative flips** (samples correct before but incorrect after updating).
6. Optionally analyze testing budgets, class ablations, predicted destinations, and score mechanisms.

### The core method

For an old-class example `x`, with frozen original-model representation `z(x)`, its true old-class centroid `c_old(y)`, and incoming centroids `c_new(j)`:

```text
A(x)   = max_j cosine(z(x), c_new(j))
B(x)   =       cosine(z(x), c_old(y))
RCM(x) = A(x) - B(x)
```

Higher RCM indicates **higher predicted post-update regression risk**. All centroids use **training** samples only. The updated model's predictions are outcomes for evaluation, **not** inputs to RCM.

## Quick start — from raw data to RQ1 ranking

Python 3.11 is a practical baseline; Apple Silicon MPS and CUDA are supported where available. Use a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt
python -m pytest -q

# Public NVD JSON feeds; network access and sufficient disk space required
python -m scripts.download_nvd --years 2022 2023 2024 2025
python -m scripts.prepare_cve --input data/raw/cve.csv --output data/processed/cve_25_22

# Original classifier
python -m scripts.train_old_cwe --output-dir outputs/old_cwe_seed42 --seed 42

# Must be executed BEFORE updating (or run separately using the frozen old checkpoint)
python -m scripts.score_preupdate --model-dir outputs/old_cwe_seed42/best_model --output-dir outputs/preupdate_seed42

# Incremental update; no RCM-based replay selection
python -m scripts.update_cwe --old-model-dir outputs/old_cwe_seed42/best_model --preupdate-csv outputs/preupdate_seed42/preupdate_scores.csv --output-dir outputs/update_seed42 --seed 42 --replay-fraction 0.05

# RQ1
python -m scripts.evaluate_rq1 --regressions outputs/update_seed42/old_test_regressions.csv --output-dir outputs/rq1_seed42
```

**Important:** the full run trains transformer classifiers and extracts embeddings; it is not a quick unit test. Rebuilding public feeds at a later date may yield changed rows, labels, or counts. For an exact replication compare the generated manifest and environment against the original run.

## Reproduce analyses from an existing regression CSV (no training)

If you already have `outputs/update_seed42/old_test_regressions.csv` and `data/processed/cve_25_22/manifest.json`, skip model training:

```bash
python -m scripts.analyze_regressions
python -m scripts.experiment2_ablation
python -m scripts.experiment4_mechanism
```

**Experiment 3** (`scripts.experiment3_diagnosis`) also requires the frozen original model and prepared training/test CSVs to recompute embeddings for Top-3 destinations; it does **not** retrain.

See [docs/REPRODUCE.md](docs/REPRODUCE.md) for input/output contracts and [docs/RESEARCH_MAP.md](docs/RESEARCH_MAP.md) for every experiment and which questions it answers.

## Current pilot findings (one update, seed 42)

- 10,321 originally correct old-class test cases; **818 negative flips**, of which 743 landed in incoming classes.
- RCM vs old-model softmax-margin risk: **Recall@5% 48.41% vs 36.92%**, but **AUROC 0.882 vs 0.927**.
- RCM's predicted incoming destination agrees **Top-1 50.47% / Top-3 76.99%** among the 743 flips into incoming classes.
- Mechanism diagnostics indicate that old→incoming and old→old regressions exhibit different pre-update risk patterns.

These results are **exploratory, not generalization claims**. Evaluation uses a random stratified split and one model update; independence of near-duplicate CVE descriptions, temporal shift, multiple seeds, and different incoming classes require additional work.

## Repo map

| Area | Purpose |
| --- | --- |
| `rcm/` | Reusable scoring, data preparation, evaluation and diagnostic functions |
| `scripts/download_nvd.py`, `prepare_cve.py`, `train_old_cwe.py`, `score_preupdate.py`, `update_cwe.py`, `evaluate_rq1.py` | **Core reproducible pipeline** |
| `scripts/analyze_regressions.py`, `experiment2_ablation.py`, `experiment3_diagnosis.py`, `experiment4_mechanism.py` | Optional / exploratory analyses, **not necessary** to reimplement RCM |
| `tests/` | Unit tests for data, algorithm, metrics and analysis helpers |
| `data/`, `outputs/` | Local inputs and generated artifacts; not a substitute for reproducible scripts |
| `docs/` | Reproduction guide, experiment map, method specification |

**For teammates implementing from scratch:** start with the short method specification in [docs/REPRODUCE.md](docs/REPRODUCE.md) and compare your scores on the same split/old checkpoint. Avoid copying all exploratory analyses as part of the independent implementation.

## Collaboration

The primary source is the `feature/rcm-experiment-foundation` development branch. Please open an issue or PR for any different update method (e.g., full retraining from scratch versus incremental fine-tuning): these are *distinct experimental conditions* and must be evaluated on the same eligible test cohort for a fair comparison.
