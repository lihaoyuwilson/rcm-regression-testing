# Inspect why RCM's advantage changes

This is a separate, CPU-capable analysis of **existing saved artifacts**. It
never invokes the experiment suite, trains V0/V1, initializes a model, downloads
checkpoints, resplits data, or recreates caches. The original
`notebooks/run_experiments_colab.ipynb` is unchanged.

## Colab: Run all

[Open the analysis notebook in Colab](https://colab.research.google.com/github/khalayli/rcm-regression-testing/blob/codex/inspect-rcm-advantage/notebooks/inspect_rcm_advantage_colab.ipynb)

1. Open `notebooks/inspect_rcm_advantage_colab.ipynb` and select a **CPU** runtime.
2. For this private repository, grant Colab GitHub access to open the notebook.
   Enable a read-only `GITHUB_TOKEN` in **Colab Secrets** for cloning/fetching.
   The token is passed in a transient Git environment header, never embedded in
   a repository URL, command argument, saved configuration, or printed output.
3. Review the first settings cell. Defaults are:

   ```python
   REPO_REF = "codex/inspect-rcm-advantage"
   OUTPUT_NAME = "rcm-all-bf16-b32-v1"
   EXPERIMENT_ROOT = "/content/drive/MyDrive/rcm-experiments/rcm-all-bf16-b32-v1"
   INCOMING_COUNT = 22
   UPDATE_SEEDS = [43, 44, 45]
   DISPLAY_SEED = 43
   BUDGET_PCT = 5
   PROJECTION_SEED = 42
   ALLOW_INFERENCE_FALLBACK = False
   ```

   Use a ref or exact commit **containing this analysis**. After merging, `main`
   works. A ref without the new implementation fails explicitly. The old
   experiment branch is not used. No `/smoke` suffix is appended.
4. Choose **Runtime → Run all**, authorize the initial Drive mount, and review
   the discovered run table, validation status, figures, and essential tables.
   Subsequent analysis requires no interactive prompts. Partial results and
   exact missing paths appear in the final cells.

The rank and embedding HTMLs initially show seed 43 and provide a seed menu.
All configured seeds also have static exports. The map includes a class-focus
menu; `CLASS_FOCUS = "CWE-79"` optionally selects an initial highlight. Highlighting
never refits PCA, changes coordinates/axes, or changes metric denominators.

## CLI

From a checkout containing the new implementation (Python 3.11+):

```bash
python -m pip install -r requirements-analysis.txt
python -m scripts.visualize_regressions \
  --experiment-root /content/drive/MyDrive/rcm-experiments/rcm-all-bf16-b32-v1 \
  --incoming-count 22 --update-seeds 43 44 45 --display-seed 43 \
  --budget-pct 5 --projection-seed 42
```

The experiment root may be any local mount of the same saved outputs. All new
analysis files go **only** to `<experiment-root>/diagnostics/rcm_advantage_c22`.
There is no output-directory option that could overwrite training artifacts.
The CLI exits 0 for complete validated analysis, 1 for partial results (including
saved-metric discrepancies), and nonzero with an exception for blocked core
validation. Missing embedding caches preserve the rank/subtype figures and
tables and replace any earlier map with an explicit unavailable notice.

Run selection uses `runs/*/identity.json` configurations, matching the three
strategies, incoming count, and update seeds. The table prints status, score
identity and directory before analysis. It never selects a first arbitrary
match. If there are multiple candidates, pass `--run-overrides overrides.json`,
where the JSON maps `"strategy:seed"` to an exact directory **basename**:

```json
{
  "replay_continuation:43": "c22-replay_continuation-seed43-<actual-config-hash>"
}
```

Set `RUN_OVERRIDES` equivalently in Colab. An explicit override resolves ambiguity
but does **not** waive compatibility/provenance validation. Missing runs are
reported and remain missing panels; analyses of the available comparable runs
are retained. Smoke and integration outputs are rejected unless explicitly
allowed for the synthetic demonstration below.

## Artifact contracts and checks

Required root metadata: `resolved_config.json`, `suite_status.json`, and
`v0_identity.json`. `resolved_paths.json` and `summary/{individual,aggregate}.json`
are inventoried for audit context. Each selected run requires `identity.json`,
`active_manifest.json`, `metrics.json`, `old_test_regressions.csv`, and
`complete.json`. Run identities and completion hashes for the analysis inputs
are checked; large V1 checkpoint trees are not rehashed or required for these
artifact-only diagnostics.

CSV rows are joined by **CVE ID**, never saved row order. Validation checks unique
nonempty IDs; equal old-test and eligible cohorts; true/original labels; V0
predictions; flags; finite frozen scores; CWE mappings; incoming classes and
training selection; saved V0, data, code/dependency, tokenizer/scoring, pretrained,
and replay provenance. Scores and predicted culprit CWEs must be frozen across
all compared strategies/seeds. Destinations use saved old/incoming CWE sets,
not a fixed numeric threshold. Ineligible previously wrong tests never enter
rankings or regression subtype denominators.

The analysis reproduces per-run eligible counts, negative flips, subtype counts,
and both methods' selected counts, findings and recalls from `metrics.json`.
`saved_metric_comparison.csv` lists discrepancies and the convention used; a
cause is not invented if the saved metrics disagree. The historical 10,324
eligible / 517 selected at 5% are comparison notes only. Every denominator and
cutoff comes from the files.

The embedding cache chain is:

```text
run/metrics.json: score_identity
  → cache/<score_identity>/metadata.json: key.frozen
    → old_train, incoming_train, old_test cache identities
      → each metadata.json and arrays.npz
```

The exact suite score-cache schema is imported from `rcm.experiments.cache`, but
no cache-writing helper is called. Readers validate content-addressed keys,
array SHA-256 checksums, checkpoint identity, tokenizer identity/settings,
sequence length, scoring schema, sample IDs, label alignment and dimensions.
NumPy loads always use `allow_pickle=False`. The subset score cache is compared
against the CSVs, and original-dimensional cosine scores are reproduced from
training centroids before showing the map.

`active_manifest.json → incoming_train_ids` selects the rows actually used.
Incoming cache labels are **original** labels; `active_to_original` translates
the class list for centroid calculation. Unselected pool rows do not contribute.
Mean centroids use original training vectors exactly as the scoring code does,
then L2 normalization. No test-derived centroids are used.

## Reading the three figures

1. **`rank_comparison.html`**: RCM versus Softmax ordinal rank percentiles, shared
   across every strategy/seed. Lower means earlier testing. Top-budget regions
   end at `100*k/N`, accounting for ceiling rounding. The annotations give actual
   selected tests, regressions found, overlap and exclusive findings. Hover
   shows CVE, true/updated CWE, category, scores/ranks and RCM culprit.
   `replay_rcm_transitions.csv` tracks the same RCM-selected replay regression
   CVEs in each paired full-data/fresh condition.
2. **`detection_by_type.html`**: old→wrong-old and old→incoming subtype recalls,
   subtype mixture shares, and weighted paired recall contributions. Each method
   selects its top k from the **entire eligible cohort first**. Seed points and
   means ± **sample** SD are shown. Paired RCM−Softmax differences are computed
   within each run before aggregation; repeated CVEs are never pooled.
3. **`frozen_embedding_map.html`**: one shared PCA of saved **frozen V0 final
   hidden-state CLS** embeddings. Fit once on L2-normalized old and selected
   incoming training vectors; transform eligible normalized old tests and
   normalized raw-vector training means. The full-SVD PCA is deterministic
   (seed setting retained in metadata), and its explained variance, components,
   mean, training IDs and common axis limits are saved. Full SVD can take time
   and memory on a large CPU cohort. Strategies and seeds only recolor outcomes.
   Old/incoming centroid marker shapes differ and hover identifies their CWEs.

All distances on the map are 2D approximations of **pre-update geometry**. The
map does not depict V0→V1 representation movement, and projected overlap is not
proof of a causal mechanism. Similarities are always calculated in original
embedding dimensions. No logits, V1 vectors, or pretrained substitute encoders
are used.

For each subtype, saved tables contain total/found regressions, subtype recall,
share of all regressions, and contribution to overall recall. The exact per-run
identity is checked to numerical precision:

```text
overall RCM−Softmax recall difference (pp)
  = sum(subtype share × subtype RCM−Softmax recall difference (pp))
```

Mean weighted contributions average **per-run products**, not products of means.
Zero subtype denominators are null with explanations. If a subtype is absent
but total regressions are positive, its overall contribution is structurally
zero while its subtype recall stays null. No regressions makes overall recall,
shares and the decomposition null. SD is null with fewer than two defined seeds.

An additional paired, symmetric decomposition describes the change from replay
into each other strategy: `Δshare × mean(subtype gap)` is the mixture component;
`Δsubtype gap × mean(share)` is the within-type component. Sum both over types to
recover the advantage change. This attribution is left null when a required
subtype is absent, rather than imputing its recall. This is descriptive algebra,
not causal identification. The report includes seed ranges and conflicting signs.

## Outputs and missing artifacts

The output directory contains three self-contained offline HTML files; seven
PNGs by default (three rank seeds, three map seeds, one subtype overview);
CSV/JSON versions of discovered runs, ranked outcomes, overall/subtype detection,
paired recall decompositions, seed summaries, replay transitions, strategy-change
decompositions, and saved-metric comparisons; plus projection coordinates and
centroids, `projection_settings.json`, `cache_identities.json`,
`analysis_config.json`, `source_artifacts.json`, `artifact_availability.json`,
`validation.json`, `output_inventory.json`, and `findings.md`.

A missing file is reported by full expected path and affected visual. The first
two figures do not require embedding caches; the third is marked unavailable
if they are missing or invalid. Restore the exact saved artifacts and rerun.
Core cohort/provenance errors fail explicitly. After a blocked invocation,
consult `validation.json` before reading any files left from a previous run.

`ALLOW_INFERENCE_FALLBACK=False` is the default. **This release implements no
model inference fallback**, even when fallback intent is explicitly enabled;
it records that intent and reports the missing exact V0 cache. Thus there is no
possibility of silently substituting the original pretrained encoder. Missing
checkpoints do not block valid existing caches. Rebuilding missing vectors, if
needed, must be a separately reviewed inference-only operation using the exact
saved V0 checkpoint, data, tokenizer settings and sequence length.

## CPU tests and synthetic saved-artifact demonstration

These commands do not invoke any experiment runner or train a model:

```bash
python -m pip install -r requirements-analysis.txt
python -m pytest -q tests/test_advantage_diagnostics.py tests/test_scoring.py tests/test_data.py tests/test_pipeline.py
# The target must not already contain files; use a new directory each time.
python -m rcm.diagnostics.fixture --output work/rcm-artifact-demo
python -m scripts.visualize_regressions \
  --experiment-root work/rcm-artifact-demo --allow-integration
```

The fixture writes synthetic CSV/JSON/NPZ artifacts directly: 22 incoming CWEs,
three strategies × three seeds, shuffled CSV rows, nontrivial original/active
incoming mappings, extra unselected cache rows, and one ineligible old test.
No model object/checkpoint is created. Tests cover ID joins, ties/ceiling,
full-cohort selections, categories, exact/zero-denominator decompositions,
cache identities/checksums, common rank/projection coordinates, ambiguous and
incompatible artifacts, smoke rejection, unchanged source artifacts, notebook
validity, and preserved outputs when an embedding file is missing. Tests make
cache recreation and model/training imports fail during the artifact-only demo.

Actual Drive cohorts, source provenance, published recall numbers, cache
availability, rendering at full data size, and empirical scientific conclusions
must still be verified against the user's private experiment artifacts.

The standard `requirements.txt` includes `requirements-analysis.txt`, so the
existing `requirements-colab.txt` installation used by CI also installs pandas,
scikit-learn, Plotly and nbformat. Automatic CI runs the artifact-only tests
(the six existing model/training/suite integration cases are deselected),
checks the diagnostics CLI, and runs the synthetic saved-artifact demonstration.
The previous training and suite-runner checks remain available only through
**Actions → Unit tests → Run workflow → run_training_checks**; leave this option
off for artifact-only validation.
