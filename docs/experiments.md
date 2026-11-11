# Experiments, reproduction and methodology

## One-page reproducibility contract

**Objective:** Rank held-out labeled old-class test examples using information available **before** an update. After updating the model, observe which originally correct tests changed from correct to incorrect (negative flips).

**Inputs:** Old checkpoint/tokenizer; old training rows; incoming training rows; old held-out test rows with labels and stable CVE IDs; exact old/incoming label mapping.

**Reference implementation:**

1. Train a 25-way CySecBERT classifier on old-class training data only, selecting the checkpoint with old-class validation data.
2. Freeze the old encoder. Extract final hidden-state **CLS vectors** for old training, incoming training and held-out old test rows.
3. Mean-pool the vectors separately for each class, using training examples only. For every old test x, compute maximum cosine similarity A to the 22 incoming centroids and cosine similarity B to the true old-class centroid.
4. Compute `RCM(x)=A(x)-B(x)` and record the incoming-class argmax. Larger RCM ranks first. The pilot assumes known old-test labels; predicting old labels rather than using ground-truth old labels is a different method.
5. Compute softmax margin uncertainty with the old model: `1-(p_top1-p_top2)`. Other comparison methods include incoming similarity A and random ranking.
6. Expand to 47 labels by copying 25 original head rows and randomly initializing 22 new rows, then fine-tune with all incoming training samples and 5% random replay of old training samples. **No risk score influences the training/replay set.**
7. Run the updated classifier on old held-out tests. A negative flip is `old_prediction == true_label && updated_prediction != true_label`.
8. Rank only initially correct old test cases. Measure AP, AUROC, Recall@5%/10% and test-count budget needed for 80% flip recall. Scores are pre-update, but retrospective ranking evaluation requires post-update test outcomes.

**Do not confuse** a 5% regression-testing budget with 5% training replay. Test budget counts originally correct old tests, assuming identical per-test execution costs; pre-scoring encoder inference cost is *not included* in reported test budget.

## Public command interface

| Command | Meaning | Key outputs |
| --- | --- | --- |
| `python -m scripts.prepare_data --stage download` | Download NVD 2022–2025 yearly feeds | `data/raw/cve.csv`, source metadata |
| `python -m scripts.prepare_data --stage prepare --input data/raw/cve.csv` | Stratified split and 25+22 mapping | `data/processed/cve_25_22/{train,val,test}.csv`, `manifest.json` |
| `python -m scripts.train --stage old` | Train original classifier | `outputs/old_cwe_seed42/best_model/` |
| `python -m scripts.evaluate --stage preupdate` | Freeze encoder; calculate RCM and baselines | `outputs/preupdate_seed42/preupdate_scores.csv` |
| `python -m scripts.train --stage update` | Incremental fine-tune with replay | `outputs/update_seed42/old_test_regressions.csv` |
| `python -m scripts.evaluate --stage ranking` | Evaluate negative-flip prioritization | `outputs/rq1_seed42/ranking_metrics.json` |
| `python -m scripts.analyze --experiment budget` | Budget curves, per-class regressions | `outputs/diagnostics_seed42/` |
| `python -m scripts.analyze --experiment ablation` | Remove selected CWE groups, paired bootstrap | `outputs/experiment2_seed42/` |
| `python -m scripts.analyze --experiment diagnosis` | Top-3 incoming destinations, class association | `outputs/experiment3_seed42/` |
| `python -m scripts.analyze --experiment mechanism` | RCM decomposition and flip types | `outputs/experiment4_seed42/` |

Each stage accepts its original underlying script flags. Full runs train two classifiers and embed many examples. For a smoke test:

```bash
python -m scripts.train --stage old --max-train-samples 200 --max-val-samples 100 --max-steps 10 --output-dir outputs/old_smoke
python -m scripts.train --stage update --max-new-samples 200 --max-replay-samples 100 --max-steps 10 --output-dir outputs/update_smoke
```

The smoke test is for checking wiring, **not scientific accuracy**. The update smoke example assumes you have prepared data, original checkpoint and full pre-update score CSV in their default paths.

## Research results and interpretation

One seed-42 CVE update: 10,321 originally correct old tests; 818 regressions; 743 flip to newly added labels, 75 to different old labels. RCM discovers 396/818 at 5% test budget versus softmax 302/818. At 10%, RCM discovers 536/818 versus softmax 499/818. Original model old-test accuracy 91.03%; updated model old-test accuracy 84.22%.

Ablating CWE-770 and CWE-787 from evaluation leaves RCM Recall@5% 55.57% vs softmax 45.95%; at 10%, RCM 69.76% vs softmax 73.65%. These post-hoc population exclusions do not establish causal influence.

On 743 incoming-destination flips, nearest incoming centroid matches the updated prediction 375 times at Top-1 and 572 at Top-3. This **is not proof of root cause**.

Mechanism exploration: comparing each regression type against unchanged old examples, incoming similarity is weak for old→old errors while old-model softmax uncertainty is strong. All reported findings need independent updates/seeds for generalization.

## Suggested independent comparisons

1. **Code-level replication:** same input files, trained checkpoint, update procedure, and metrics; compare sample-level scores and predictions by CVE ID.
2. **Change of update method:** train a fresh 47-way classifier on all old+new training samples, keeping old-test cohort, label mapping and test split fixed; report training budget and data volume. This probes an entirely different update condition. Do not call this a code-level replication.
3. **Replication across seeds:** hold prepared dataset, old model and pre-update scores fixed, rerun update with independent seeds; report results across runs.
4. **Transfer beyond CVE:** use a different dataset/model with appropriately defined representation and centroids.

## Known limitations

Random stratified CVE splits do not emulate chronological deployment, and related CVE descriptions can leak information across splits. NVD feeds evolve, so pinning the exact source and class manifest is important. Validation used for selecting checkpoints must be kept distinct from held-out evaluation outcomes. Metrics from a single model update do not support broad causal/generalization claims. No improved RCM weighting should be selected on the same outcomes on which performance is reported.

## Controlled experiment suite

The new public entry point keeps orchestration in `rcm/experiments/suite.py` and
reusable configuration, cohort selection, initialization/training, caching,
evaluation, and reporting in separate modules under `rcm/experiments/`. Existing
`prepare_data`, `train`, `evaluate`, and `analyze` commands retain their flags and
defaults. The suite reuses their data preparation, global replay sampler,
`CVEDataset`, frozen final-layer CLS extraction, training-centroid construction,
RCM formula, negative-flip definition, macro F1, and ranking metrics.

### Local execution

Use Python 3.11 or 3.12. PyTorch >=2.6 is required for safe Trainer optimizer/RNG
state loading. The validated suite stack pins Transformers and Accelerate in
`requirements-colab.txt`; it also includes the ordinary requirements.

```bash
python -m venv .venv
source .venv/bin/activate
# CPU-only machines can first install torch from https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-colab.txt
python -m pytest -q

# Fully offline fixture, tiny real BERT, V0 + 9 V1 integration checks; seconds on CPU.
python -m scripts.run_experiments --config configs/experiment_smoke.json --profile smoke --resume

# Inspect the scientific plan without downloading data or training.
python -m scripts.run_experiments --config configs/experiment_suite.json --profile all --plan-only

# Full single-GPU sequential suite: download/prepare and train V0 only if needed.
python -m scripts.run_experiments --config configs/experiment_suite.json --profile all --resume
```

Run the smoke profile before the full experiment. Its synthetic five-class data
and locally initialized masked-LM source are **integration checks only**. It
executes preparation, a two-class V0, frozen embedding caches, nested incoming
counts 1/2/3, all three independent V1 strategies, held-out evaluation, bootstrap,
aggregation, four plots, and resumable checkpoints without network/model downloads.
Its metrics are unsuitable for scientific conclusions. Fresh *scientific* training
always starts task fine-tuning from the original pretrained CySecBERT source.

Copy `configs/experiment_suite.json` to your own configuration. Set
`prepared_data_dir` to an existing prepared directory and `v0_checkpoint` to an
existing `best_model` directory to reuse them. Relative paths resolve from the
command's working directory. Set `data_split_seed`, `old_count`, and `pool_count`
to the supplied manifest's values; incompatible values fail explicitly. An
external V0 must have exactly the old CWE mapping and its saved tokenizer. The
suite records its content fingerprint and the declared V0 seed; independently
verify a supplied checkpoint's training provenance. If no prepared data is
supplied, NVD 2022–2025 feeds are downloaded using `rcm.nvd`, fingerprinted, and
prepared once. `source_csv` can replace downloading with an existing source CSV.
No old split is regenerated for a subset or repetition.

### Colab: Run all

Open [`notebooks/run_experiments_colab.ipynb`](../notebooks/run_experiments_colab.ipynb)
in Colab, or use [Open in Colab](https://colab.research.google.com/github/khalayli/rcm-regression-testing/blob/codex/controlled-experiment-suite/notebooks/run_experiments_colab.ipynb).
Select **Runtime → Change runtime type → GPU**, edit the first settings cell,
then choose **Runtime → Run all**. Initially leave `SMOKE = True` to validate the
whole integration. Change `SMOKE = False`, `PROFILE = "all"`, and select a new
`OUTPUT_NAME` for the full 18-condition scientific suite. Pin `REPO_REF` to an
implementation commit for long runs. Once merged, `main` also contains the runner.

The repository is private. Authorize Colab's GitHub access to open it; cloning
inside the runtime additionally needs a read-only GitHub token in Colab **Secrets**,
named `GITHUB_TOKEN`, with notebook access enabled, or an already accessible
checkout at `REPO_DIR`. The token is sent through Git's environment-only HTTP
header and never placed in the URL, saved config, or logs. Set the secret name to
an empty string for a public fork. The first cell also groups optional prepared
and V0 paths, output directory, persistence, all variation seeds, counts, bootstrap,
and per-strategy training settings. Drive mounting happens before execution;
there are no authorization prompts inside the experiment loop.

Dependencies install using `sys.executable`. Separate Python processes avoid
stale notebook-kernel imports after installation. The notebook prints Python,
PyTorch, Transformers, Accelerate, CUDA and GPU information, prints the plan,
runs the suite, shows individual/aggregate tables and the four plots. With Drive
persistence enabled, files are written directly under
`/content/drive/MyDrive/rcm-experiments/<OUTPUT_NAME>/` (smoke adds `/smoke`). These
are generic defaults, not personal paths. Set `PERSIST_TO_DRIVE = False` for
local `/content` storage, which does not survive runtime deletion. Full experiments
run sequentially; both total training time and retained checkpoint storage can
be substantial.

### Profiles and restrictions

| Profile | Conditions | Unique V1 runs with default seeds |
| --- | --- | ---: |
| `training_comparison` | 22 incoming × 3 strategies × seeds 43/44/45 | 9 |
| `class_sweep` | 3/5/8 incoming × replay × seeds 43/44/45, plus 22-class replay reference | 9 additional; 12 standalone |
| `all` | Union of the above with shared reference deduplicated | 18 |
| `full_factorial` | 3/5/8/22 incoming × 3 strategies × seeds 43/44/45 | 36 |

`class_sweep` reuses verified reference conditions from `training_comparison` in
the same output directory. When run alone it computes the three missing reference
runs. Profile membership and requested-percentage display labels are excluded
from scientific condition identities, so switching profiles does not retrain
the same condition. The printed plan includes reference dependencies.

Configuration can restrict `strategies`, `incoming_counts` and `update_seeds`;
CLI overrides are also available:

```bash
python -m scripts.run_experiments --config configs/experiment_suite.json \
  --profile class_sweep --strategies replay_continuation --counts 3 5 \
  --seeds 43 --resume
```

Counts restrict the sweep/factorial sizes; `reference_count` controls the
comparison/reference size (default 22). `sweep_strategy` defaults to replay;
if excluded by the strategy restriction, no sweep conditions are planned.
Overlapping conditions and repeated seeds/counts are deduplicated. The suite
rejects an empty plan and invalid pool counts or training budgets before V0 training.

### Scientific controls

**Strategies.** `replay_continuation` starts from V0 and trains all selected
incoming training samples plus the fixed global random 5% old replay buffer.
`full_data_continuation` starts from the same V0 and trains all old training
samples plus those same incoming samples. Both keep V0's encoder, pooler, and
old classifier rows bit-for-bit at initialization and add only active incoming
classifier rows. Each Trainer creates a fresh optimizer. `fresh_training`
loads the original pretrained `markusbayer/CySecBERT` encoder, initializes a new
task head for exactly the active old+incoming classes, and uses the identical
training rows, order, and validation cohorts as full-data continuation. It
never inherits V0's fine-tuned encoder or task head. Conditions never initialize
from another V1. The offline smoke source is the explicitly labeled exception
used only to exercise integration without downloading a pretrained model.

`training.default` controls epochs, max_steps, batch size, gradient accumulation,
maximum sequence length, learning rate, weight decay, warmup ratio, precision
(`fp32`, `fp16`, `bf16`), gradient checkpointing, checkpoint interval, logging
interval, and retained Trainer state count. Override each under
`training.<strategy>` or `training.v0`. Defaults are three V0/continuation epochs
and **ten fresh-training epochs**, rather than assuming a short update schedule
is adequate for new task training. These are configurable starting schedules;
inspect saved training loss and validation histories for convergence. Precision
other than fp32 requires CUDA; GPU behavior has not been validated by the CPU
integration tests. The resolved settings and Trainer arguments are saved.

**Checkpoint selection.** V0 maximizes old-class validation accuracy. Every V1
maximizes the unweighted mean of old-group accuracy and incoming-group accuracy,
preserving the original workflow's group-mean criterion despite imbalance.
Validation is evaluated each epoch (including the terminal partial epoch for a
step-limited run). Equal scores retain the earlier evaluated checkpoint. Test
regressions never influence selection, schedules, risk formulas, replay, or
training data. Actual optimizer steps, training examples processed (including
repeated epochs), selected epoch/step, validation history, and runtime are saved.

**Incoming classes.** Percentages are additions relative to the original 25,
rounded to the nearest integer with **half values rounded up**: 10%→3 (12%
actual), 20%→5 (20%), 30%→8 (32%). The 22-class reference is 88%, not 22/47.
Use `incoming_percentages` or explicit `incoming_counts` (which take precedence).
Reject zero or unavailable counts. Defaults retain the incoming manifest order
and use its prefixes, so 3 ⊂ 5 ⊂ 8 ⊂ 22. An integer `subset_seed` shuffles that
order once, independently from data/update/replay seeds. The active classifier
has exactly 25+k outputs. Old IDs remain unchanged; incoming IDs are compacted.
Every active manifest contains original CWE identities and both numeric mapping
directions. All incoming training/validation/test cohorts and centroid comparisons
contain only selected classes.

The natural-distribution sweep **varies class count together with composition
and data volume**; it is not an isolated causal test of count. For a separate
control set `incoming_train_budget` to a fixed positive integer in another output
directory. Allocate `budget // k` rows per class, with the first `budget % k`
classes in the nested order receiving one extra, without replacement. The
independent `incoming_sample_seed` controls row selection. Reject requests
exceeding any class's training availability or providing fewer than one per
class. Validation and test splits remain unchanged; selected training IDs are
saved, and incoming centroids use exactly those selected rows. Tables and plots
label this `fixed_incoming_budget` separately from `natural_distribution`.

**Independent variation.** `data_split_seed`, `v0_seed`, `subset_seed`,
`replay_seed`, and `update_seeds` are distinct. Defaults fix data and V0 at seed
42, preserve incoming order (`subset_seed=null`), globally sample replay with
seed 42 once, and vary V1 training at 43/44/45. Replay follows the existing
`select_old_replay` rule: `max(1, round(0.05 * old_training_size))`, with Python's
round-to-even rule, sampled uniformly from the entire old training pool. It is
not balanced by class and may omit rare classes. `replay.json` saves IDs and
coverage including zeros for uncovered classes. Reuse those exact IDs across
counts and update seeds. Per-run files save available/actual training class
frequencies, old/new counts, and incoming-to-replay and incoming-to-old ratios.

**Frozen scores.** Keep final-layer CLS embeddings of frozen V0 and mean
centroids of training rows only. RCM stays `max(active incoming cosine) −
true old cosine`; Softmax stays `1 − (p_top1 − p_top2)` from V0. Larger scores
rank first. Subsets share old train/test embeddings, old predictions, and
Softmax scores; RCM is recalculated using active incoming training centroids.
Within a subset the exact cached score arrays serve all strategies and update
seeds. Content-addressed cache keys include full V0 checkpoint/tokenizer content,
input IDs/text/labels/phase/CWE, tokenizer options/backend/vocabulary, sequence
length, embedding definition, centroid/scoring configuration, active mapping,
and selected incoming-training IDs. Metadata and stored-array checksums detect
incompatible or corrupt caches. No V1 outcome enters a score key or formula.

### Evaluation and uncertainty

The held-out old test cohort is identical throughout. Negative flips are exactly
`V0_prediction == true_label && V1_prediction != true_label`. Rankings and budgets
use **only V0-correct old tests**. Both methods sort descending by score and break
ties by ascending stable CVE ID. At each budget k is
`ceil(eligible_count * budget_percent / 100)`; no eligible tests means k=0.

Predefine **Recall@5%** as primary. Save AUROC (half-credit ties), AP (precision
at positive ranks, deterministic ID tie order), recall/precision/found/selected
at 1/2/5/10/15/20/30/50/100%, the dense per-test recall curve, and the exact
minimum test-count/fraction needed for 80% observed-regression recall. Compare
RCM minus Softmax recall in percentage points and additional regressions found.
Also save V0/V1 old accuracy, V1 incoming accuracy, macro F1, flip counts/rates
over all old tests and eligible tests, old→old/old→incoming counts, and per-CWE
support, correct count, precision/recall/F1 and flip counts. Sample outputs keep
original labels, mapped labels, predicted CWEs, eligibility and negative flips.

Zero-regression runs remain in individual and aggregate tables. Their recall,
AP, AUROC and budget80 are null with an explanation; selected-test precision
is zero when tests exist. Empty eligibility makes precision null as well. AUROC
is null if every eligible test regressed. Undefined values are never converted
to zero for averaging. Summaries save the number of defined runs for every
metric; sample SD is null with fewer than two defined runs. No conclusion assumes
RCM outperforms Softmax.

Paired RCM–Softmax differences are computed **within each update**, then means
and sample SD are computed across update seeds; predictions are never pooled as
independent repetitions. Individual seed points accompany means/error bars in
plots. The paired bootstrap adapts `rcm.analysis.paired_bootstrap`, resampling
identical CVEs for both methods and retaining stable-ID ties. Configure
`bootstrap_seed` and `bootstrap_repetitions` (0 disables it). Percentile 95%
intervals describe **within-run test-sample uncertainty**, not variation across
training seeds. Save requested/used replicates and zero-positive resamples;
undefined intervals remain null. Related CVEs can violate bootstrap independence.

### Artifacts and recovery

Default output: `outputs/experiment_suite/` (smoke: `outputs/experiment_smoke/`).
Generated data, model states, caches, and reports are ignored by Git.

```text
resolved_config.json; invocations/*.json  resolved configurations and planned conditions
resolved_paths.json                       effective data/checkpoint/output paths and device
provenance.json                          repository commit, source hashes, dependency/Python versions
data_manifests/<hash>/                   original split CSV snapshots, manifest and fingerprints
source/; preparation.json                NVD/source fingerprints and preparation configuration
pretrained_source/                      pinned local copy of the original pretrained source
v0/; v0_identity.json                    V0 training states or supplied-checkpoint content identity
replay.json                             single replay selection, class frequencies and coverage
cache/<hash>/                           frozen embeddings/predictions and subset scores + checksums
runs/c<count>-<strategy>-seed<seed>-<hash>/
  identity.json; active_manifest.json    full run identity and bidirectional active CWE mappings
  data_counts.json                      incoming/replay IDs, counts, frequencies and ratios
  training/                             resolved settings, progress, history, selection, best_model
    trainer/checkpoint-*/               optimizer/scheduler/RNG/data position + validation winner
  old_test_regressions.csv               all fixed old tests, scores, predictions, eligibility, flips
  incoming_test_predictions.csv          selected incoming test predictions and original CWE identities
  metrics.json; per_cwe.csv              behavior/ranking/paired bootstrap and per-CWE metrics
  recall_curve.csv; budget_metrics.csv   dense curve and predefined-budget comparisons
  complete.json                         configuration identity and output checksums
  failure.json                          any condition failure and traceback
summary/
  individual.{csv,json}                  each seed retained, even for null metrics
  aggregate.{csv,json}                   means, sample SD and defined-run counts
  budget_comparisons.csv                 paired individual differences at every budget
  budget_aggregate.{csv,json}            means/SD across seeds for every budget
  recall_vs_budget.png; recall_vs_class_count.png
  paired_strategy_differences.png; model_behavior.png
suite_status.json; suite_failure.json    completed/failed conditions or a setup-stage failure
colab_execution.log                     persistent live process log (notebook)
```

Use the same command with `--resume` after interruption. Skip a condition only
when its full identity and completion-artifact checksums match. Run directories
include configuration hashes; another strategy/seed/schedule cannot overwrite
an unrelated run. Changed common V0/data configuration is rejected in its existing
directory; use another output directory. Each invocation records its requested
profile/restrictions, while shared reference conditions reuse the same identity.

Training saves periodic Trainer states (`save_steps`, default 100), and saves
at epoch boundaries **after validation**. Each durable state includes its matching
validation winner. The newest checkpoint must have a verified completion marker;
partial/corrupt checkpoints are ignored in favor of a prior compatible state.
Resume restores the same run's optimizer, scheduler, RNG and training position;
it never uses a V1 resume checkpoint as the initialization source for a different
condition. V0 recovery is separate. Before the first durable state, recovery
restarts from that condition's declared initialization. Work since a crash's last
durable checkpoint may repeat; training step/example/runtime totals describe
durable work, not discarded computations. Best models and final training histories
are checksummed independently. A damaged completed training artifact fails
explicitly rather than being silently accepted.

Failures save tracebacks and the runner continues other independent V1 conditions,
aggregates completed results, records incomplete suite status, and exits nonzero.
Setup-stage failures save `suite_failure.json`. Partial summaries must not be
interpreted as a completed planned experiment. A successful retry clears stale
failure records. Keep code, dependencies, data, and original source fixed when
resuming; changed identities trigger explicit errors or a distinct run directory.

### Validation coverage

`tests/test_experiments.py` adds CPU checks for nested subsets and percentages,
fixed old cohorts, active remapping, training-budget allocation, replay reuse,
active-only RCM, cache integrity, fixed score reuse, eligible denominators and
ID ties, undefined metrics, paired bootstrap, planning/deduplication, initialization
parameter equality, interrupted optimizer/RNG/selection recovery, and a complete
offline smoke suite plus verified resume. The suite preserves existing tests.
Full CySecBERT training, NVD download volume, Colab Drive authorization and CUDA
mixed precision require a real GPU/Colab run and are not established by the CPU
fixture. No expensive scientific grid is launched during implementation testing.
