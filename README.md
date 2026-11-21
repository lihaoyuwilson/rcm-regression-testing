# Relative Centroid Margin (RCM)

**Research prototype:** Predict which previously correct tests will regress after a class-incremental model update, using features from the *frozen original model*.

**Reference experiment:** CySecBERT, 25 original CWE classes → 47 total classes (22 incoming), 5% old-data replay. The proposed score is:

```text
A(x)   = max cosine(old_encoder(x), incoming_training_centroid)
B(x)   = cosine(old_encoder(x), own_old_training_centroid)
RCM(x) = A(x) - B(x)                 # larger = higher predicted regression risk
```

Both sets of centroids come from **training data**, never the test set. The baseline uses the true old-class label for B(x) because the study concerns labeled regression tests. The updated model and observed negative flips are **not** used to compute the risk scores.

## Quick start

Python 3.11 recommended. Use your normal MPS, CUDA, or CPU environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

### Run the core experiment

```bash
# Download official NVD feeds (internet required) and prepare a random stratified split
python -m scripts.prepare_data --stage download --years 2022 2023 2024 2025
python -m scripts.prepare_data --stage prepare --input data/raw/cve.csv

# Fine-tune the original 25-class classifier
python -m scripts.train --stage old --output-dir outputs/old_cwe_seed42 --seed 42

# Pre-update scores with FROZEN old encoder
python -m scripts.evaluate --stage preupdate \
  --model-dir outputs/old_cwe_seed42/best_model \
  --output-dir outputs/preupdate_seed42

# Fine-tune 25→47 with random replay (RCM is NOT used to select replay)
python -m scripts.train --stage update \
  --old-model-dir outputs/old_cwe_seed42/best_model \
  --preupdate-csv outputs/preupdate_seed42/preupdate_scores.csv \
  --output-dir outputs/update_seed42 \
  --seed 42 --replay-fraction 0.05

# Compare risk rankings against actual negative flips
python -m scripts.evaluate --stage ranking \
  --regressions outputs/update_seed42/old_test_regressions.csv \
  --output-dir outputs/rq1_seed42
```

Training and frozen embedding extraction are substantial workloads. For a short local integration check see [docs/experiments.md](docs/experiments.md).

### Optional analyses (existing CSV; generally no model training)

```bash
python -m scripts.analyze --experiment budget
python -m scripts.analyze --experiment ablation
python -m scripts.analyze --experiment mechanism
# Diagnosis additionally loads the frozen original checkpoint to compute Top-3
python -m scripts.analyze --experiment diagnosis
```

All stage-specific options can be appended to the same command (e.g., `--regressions`, `--manifest`, `--output-dir`, `--bootstrap`).

## Project layout

```text
rcm/                  # Core library and reusable analysis functions
  scoring.py          # RCM and negative flip definitions
  data.py             # CVE preparation
  nvd.py              # Public NVD extraction
  update_data.py      # Replay and class mapping
  evaluation.py       # Ranking metrics
  analysis.py         # Optional budget/ablation/diagnostic/mechanism helpers
  workflows/          # Internal stages, not the public command-line API
scripts/
  prepare_data.py     # --stage download|prepare
  train.py            # --stage old|update
  evaluate.py         # --stage preupdate|ranking
  analyze.py          # --experiment budget|ablation|diagnosis|mechanism
tests/
  test_data.py
  test_scoring.py
  test_pipeline.py
docs/experiments.md   # Reproduction contracts, detailed experiments and caveats
```

The internal `rcm/workflows/` modules keep distinct training/inference stages isolated; collaborators should use the four documented commands. This avoids massive files while providing one simple public interface.

## Pilot results (one update, seed 42)

- **10,321** originally correct old-class tests, **818** negative flips.
- RCM Recall@5% **48.41%** vs softmax-margin risk **36.92%**; RCM AP **0.635** vs **0.544**.
- Softmax AUROC **0.927** vs RCM **0.882**; RCM is not consistently better at larger budgets.
- **743/818** flips land in incoming classes; RCM predicted incoming destination Top-1 **50.47%**, Top-3 **76.99%** among those 743.
- Follow-up sensitivity/diagnostic analyses identify CWE-class concentration and differing old→incoming versus old→old risk patterns.

**Research limitations:** one update/seed; random stratified (not temporal) CVE split; potential near duplicates and feed revisions; unequal training/inference costs not yet modeled. Do not use the observed seed-42 flips to tune an improved ranking and then claim an unbiased test on that same update.

## Collaboration and independent reproduction

See [docs/experiments.md](docs/experiments.md) for the **minimal algorithm contract**, inputs/outputs, and a full-retraining comparison design. A teammate reimplementing RCM does **not** need to reproduce our four optional analyses. Comparing incremental fine-tuning with all-class retraining is a **different model-update condition**, not a code-only reimplementation.

Generated `data/`, `outputs/`, and model checkpoints should stay outside Git. A clean branch is also available without modifying the experiment foundation.
