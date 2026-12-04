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

To regenerate every result from scratch, follow [docs/reproduce.md](docs/reproduce.md) (`bash scripts/reproduce.sh check` first).

Python 3.11 recommended. Use your normal MPS, CUDA, or CPU environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

### Inspect saved RCM advantage results (CPU; no training)

[Open the separate analysis notebook in Colab](https://colab.research.google.com/github/lihaoyuwilson/rcm-regression-testing/blob/main/notebooks/inspect_rcm_advantage_colab.ipynb)
· [Notebook](notebooks/inspect_rcm_advantage_colab.ipynb)
· [Analysis instructions and artifact contracts](docs/inspect_rcm_advantage.md)

Mount Drive, authorize private GitHub access, then **Runtime → Run all**. Defaults
read `rcm-all-bf16-b32-v1` and compare 22 incoming classes across strategies and
seeds 43/44/45. Three interactive figures investigate frozen risk ranks,
regression subtype detection/mixture, and shared pre-update V0 embedding geometry.
The original experiment notebook is unchanged. No experiment suite, model
training, model inference, or cache regeneration is invoked.

```bash
python -m pip install -r requirements-analysis.txt
python -m scripts.visualize_regressions \
  --experiment-root /content/drive/MyDrive/rcm-experiments/rcm-all-bf16-b32-v1
```

Only `<experiment-root>/diagnostics/rcm_advantage_c22` receives outputs. See the
analysis documentation for run ambiguity overrides, validation, missing cache
behavior, saved tables/figures, and a synthetic artifact-only demonstration.

### Compare frozen RCM variants (CPU)

[Open in Colab](https://colab.research.google.com/github/lihaoyuwilson/rcm-regression-testing/blob/main/notebooks/compare_rcm_variants_colab.ipynb)
· [Notebook](notebooks/compare_rcm_variants_colab.ipynb)
· [Execution and artifact documentation](docs/compare_rcm_variants.md)

Compare original RCM, expanded RCM, Softmax, fixed-budget combinations, and
three ablations using the nine saved 22-class updates. The analysis uses the
existing frozen V0 caches and outcomes and writes to `diagnostics/rcm_variants_c22`.
Recall at the named 5% budget is the primary measure.

### Controlled suites and Colab

The experiment suite compares `replay_continuation`, `full_data_continuation`,
and `fresh_training` from the original pretrained CySecBERT. It also sweeps
3/5/8 incoming classes against the 22-class reference, with fixed V0/data/replay
and update seeds 43/44/45. `all` runs **18 unique V1 conditions** sequentially;
`training_comparison` runs 9; `class_sweep` adds 9 and reuses 3 reference runs;
`full_factorial` runs 36. Existing stage commands below are unchanged.

[Open in Colab](https://colab.research.google.com/github/lihaoyuwilson/rcm-regression-testing/blob/main/notebooks/run_experiments_colab.ipynb)
· [Notebook](notebooks/run_experiments_colab.ipynb)
· [Configuration, controls, outputs and recovery](docs/experiments.md#controlled-experiment-suite)

In Colab select a GPU, edit the settings cell, authorize Drive, then **Runtime →
Run all**. Smoke mode is the default. Set `SMOKE = False` and `PROFILE = "all"`
for the full suite. For this private repository, give Colab GitHub access and add
a read-only `GITHUB_TOKEN` in Colab Secrets for cloning; public forks need none.
The settings include the repository ref, persistent outputs, optional prepared
data/V0, all seeds/counts, and per-strategy training schedules.

```bash
python -m pip install -r requirements-colab.txt
python -m pytest -q
# Offline CPU integration: tiny BERT, preparation, V0, all strategies, scores/reports.
python -m scripts.run_experiments --config configs/experiment_smoke.json --profile smoke --resume
# Review conditions, then launch the scientific suite on your GPU.
python -m scripts.run_experiments --config configs/experiment_suite.json --profile all --plan-only
python -m scripts.run_experiments --config configs/experiment_suite.json --profile all --resume
```

Results are under `outputs/experiment_suite/summary/`, with individual seed
results, aggregate CSV/JSON tables and four plots. Each condition retains its
active CWE mappings, incoming/replay IDs, training/validation history, selected
checkpoint, per-example predictions and metrics. Matching completed conditions
are verified and skipped; interrupted V0/V1 runs resume their own saved training
state. See the documentation before changing settings or running the optional
fixed incoming-training-volume control. Recall@5% is predefined as primary;
zero-regression runs remain present with explicit null metrics.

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

### Research-question analyses

| RQ | Owner | What it does | Docs |
|---|---|---|---|
| RQ1 APFD / RQ2 failure grouping | Ariful | APFD and budget recall for RCM, Softmax, A-only and random; CWE-taxonomy, culprit and dominant-destination analysis against chance baselines; seed-42 results in `results/ariful_seed42/` | [docs/rq2_apfd_analysis.md](docs/rq2_apfd_analysis.md) |
| RQ3 sweeps | Felix | Update-seed, replay-fraction and incoming-class-count sweeps | [docs/rq3_sweeps.md](docs/rq3_sweeps.md) |
| Final ranking robustness | Khalayli | Saved-artifact robustness of the frozen ranking across replay counts, strategies and seeds | [docs/final_ranking_robustness.md](docs/final_ranking_robustness.md) |
| CIFAR-100 feasibility | Leo | Image-domain check of the same idea: ResNet-18 trained on 90 CIFAR-100 classes and extended to 100; tests whether feature-space or CLIP proximity to the new classes predicts negative flips beyond softmax margin, plus a risk-guided replay ablation. Self-contained, with its own requirements and `run_all.sh` | [cifar100_feasibility/README.md](cifar100_feasibility/README.md) |

All analyses share one dataset split, one V0 model and one old-class test set. They differ in the update seed and, for the controlled suite, precision and batch size. See [docs/seeds_and_settings.md](docs/seeds_and_settings.md).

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
  analyze.py          # --experiment budget|ablation|diagnosis|mechanism|seeds|replay|incoming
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

## Contributors and the role of AI assistance

The research questions, the RCM method, the experiment design and each analysis were written by the team members, on their own branches: the RQ1/RQ2 analysis (`ariful-rq2-analysis`), the RQ3 sweeps (`felix`), the controlled experiment suite, advantage diagnostics and ranking robustness study (`final-ranking-robustness`), and Leo's CIFAR-100 feasibility experiment (`cifar100_feasibility/`, added unchanged from his export and committed under his name).

Claude (an AI assistant), directed by the project lead, acted only as the **integrator and organizer**. It merged the contributors' branches into one, restored PRs #1–#3 after the revert, resolved conflicts, cleaned up docs and links, wrote the reproduction runbook (`scripts/reproduce.sh`, `docs/reproduce.md`) and Colab notebook, and ran the from-scratch reproduction. Commits it made carry a `Co-Authored-By: Claude` trailer, so its changes can be told apart from the team's in `git log`.
