# Compare RCM variants using saved experiment artifacts

This exploratory comparison uses the nine saved V1 updates with 22 incoming classes. The three strategies are replay continuation, full-data continuation, and fresh training. Each uses update seeds 43, 44, and 45. Eight frozen rankings give 72 method–run evaluations. The CSV outcomes and V0 caches are read directly. The analysis runs on CPU without loading any model, running inference or training, or invoking the experiment suite.

## Run in Colab

1. Sign in to GitHub in Colab and open [`notebooks/compare_rcm_variants_colab.ipynb`](https://colab.research.google.com/github/khalayli/rcm-regression-testing/blob/codex/compare-rcm-variants/notebooks/compare_rcm_variants_colab.ipynb) from the private repository.
2. In **Secrets**, add a GitHub token with read access to the repository as `GITHUB_TOKEN` and enable notebook access. Use a CPU runtime. The notebook fetches `REPO_REF = "codex/compare-rcm-variants"` and shows the resolved commit. An exact commit containing the implementation also works.
3. Leave the settings at their defaults for `MyDrive/rcm-experiments/rcm-all-bf16-b32-v1`. Choose **Runtime → Run all** and authorize the Drive mount. The notebook installs `requirements-analysis.txt` with the active interpreter, runs the analysis in a fresh interpreter, and displays the report and eight PNGs.
4. Find the tables, PNGs and self-contained Plotly HTML files under `MyDrive/rcm-experiments/rcm-all-bf16-b32-v1/diagnostics/rcm_variants_c22`. Open the HTML files in a browser for zoom, hover and method visibility controls.

## Run from a checkout

From the root of a checkout containing the implementation, run the following with the experiment folder mounted or copied locally.

```bash
python -m pip install -r requirements-analysis.txt
python -m scripts.compare_rcm_variants \
  --experiment-root /content/drive/MyDrive/rcm-experiments/rcm-all-bf16-b32-v1
```

The discovery table lists directory, seed, strategy, completion marker and score identity. Directory names come from run identity metadata. If multiple candidates match a strategy and seed, set `RUN_OVERRIDES` in Colab or pass `--run-overrides overrides.json` to the CLI. Each key is `"strategy:seed"` and each value is the exact basename of a discovered run directory. The selected run must still pass compatibility checks.

## Artifacts and validation

The required experiment metadata is `resolved_config.json`, `resolved_paths.json`, `v0_identity.json` and `suite_status.json`. Each selected run supplies `identity.json`, `active_manifest.json`, `old_test_regressions.csv`, `metrics.json` and `complete.json`. Completion SHA-256 checks cover the consumed manifest, CSV and metrics. Checkpoint files and other unused artifacts are unnecessary. The selected runs must all be valid even when the suite status includes unrelated conditions.

CVE ID joins validate unique IDs, true and original labels, V0 predictions, eligibility, V1 label mapping, negative flips and frozen scores. Compared runs share V0, data, replay IDs, incoming selection and active label mapping, code and dependency provenance, tokenizer settings and score identity. Training settings and device must agree across seeds within each strategy. Smoke and ambiguous artifacts are rejected. Missing required files are printed by expected path. For an existing experiment directory, `validation.json` records `incomplete` and the CLI exits nonzero. Read results only when the latest validation status is `complete`.

The embedding lookup follows `metrics.json → score_identity → cache/<score_identity>/metadata.json → key.frozen`. The references resolve to `old_train`, `incoming_train` and `old_test` caches. Each cache key and `arrays.npz` SHA-256 is verified, together with checkpoint, tokenizer, label and sample provenance. Arrays load with `allow_pickle=False`. The analysis checks reconstructed `A`, `B`, original RCM and the incoming culprit against saved scores before ranking. The numeric comparison uses absolute and relative tolerances of `2e-6`. It requires the exact saved culprit CWE. Earlier experiment and diagnostics files are read-only inputs or left untouched.

## Frozen scores and ranking rules

V0 final hidden-state CLS embeddings supply all scores. Each centroid is the arithmetic mean of original training embeddings followed by L2 normalization for cosine similarity. Old centroids use all original old training rows. Incoming centroids use only the manifest’s selected incoming training IDs. The cache labels for incoming rows are original labels and are mapped through the manifest to their active classifier labels.

For a test with true old class `y`, `A` is its maximum incoming centroid cosine, `B` is its cosine to the true old class centroid, and `C` is its maximum cosine to another old centroid. Class centroids must be finite and have nonzero norms. At least two old classes are required. An exact nearest-centroid tie is resolved by ascending active numeric label, matching the original scorer’s centroid order. Equal computed `A` and `C` are recorded as a tie. Scores retain their signs and are used on their original scale.

| Method | Score or fixed ordering |
|---|---|
| `rcm2` | `A−B` |
| `softmax` | Saved V0 `softmax_margin_risk` |
| `rcm3` | `max(A,C) − B = max(A−B,C−B)` |
| `rcm2_softmax` | Alternate original RCM and Softmax |
| `rcm3_softmax` | Alternate expanded RCM and Softmax |
| `old_margin` | `C−B` |
| `incoming_only` | `A` |
| `max_competitor_only` | `max(A,C)` |

Scalar ranks sort descending by risk with ascending CVE ID for exact score ties. Each fusion starts with its RCM order and alternates with Softmax. Each turn advances past used CVEs until it can select the next unused one. If one list is exhausted, the other supplies the remainder. Every budget uses a prefix of the same complete order. The trace records the selected source, its ordinal rank in that source, and the number of duplicates skipped since the last selection.

## Budgets, comparisons and uncertainty

Eligible tests are the shared set where V0 prediction equals the true label. A regression is an eligible test that V1 predicts incorrectly. All rankings use this entire population. Regressions are grouped by whether V1 predicts another old CWE or an incoming CWE. Per-CWE rows group observations by true old CWE and include zero-regression classes.

The full curves use every integer `k` from 0 through `N`, at actual budget `100k/N`. The named budgets are 1, 2, 5, 10, 15, 20, 30, 50 and 100%, using `min(N, ceil(N * budget_pct / 100))` selections each. Counts and cutoffs come from the input cohort. At the origin, findings are zero and precision is undefined. Jaccard overlap is undefined for two empty selections. Recall is undefined whenever the corresponding overall, subtype or CWE regression count is zero. For an empty cohort the origin’s displayed budget is 0 and no test is selected.

The analytical random reference has expected findings `kR/N` for `R` regressions and expected recall `k/N` when `R > 0`. Whole-curve discovery AUC is the trapezoidal integral of recall over budget fraction from 0 to 1. Expected random AUC is 0.5 when defined. Budget@80% is the first prefix with findings at least `ceil(0.8 * R)`, expressed as a count and an actual percentage. Both whole-curve metrics are undefined when `R = 0`.

The primary metric is paired Recall@5%. Differences are computed as proposed minus comparator in percentage points within each run. The seven planned comparisons are expanded vs. original, expanded vs. old margin, expanded-plus-Softmax vs. original-plus-Softmax, expanded-plus-Softmax vs. Softmax, expanded-plus-Softmax vs. expanded, original vs. incoming only, and expanded vs. max competitor only. The last two test the effect of subtracting `B`. A larger score for an individual test can still coexist with different regressions gained and lost at the same budget.

Counts and CVE records describe exclusive gains, losses, newly selected non-regressions, and the intersection and Jaccard overlap of selections. Net findings equals gains minus losses. The report summarizes the `A`, `C` and tie composition of the expanded methods’ gained and lost regressions and their concentration across true CWEs. All comparisons have per-CWE, subtype, and dominance tables at named budgets.

Seed results remain separate. Strategy summaries give the arithmetic mean, sample SD (`ddof=1`) and number of defined runs. Undefined metrics use blank CSV fields. Seed SD describes variation across these updates. The seeds share V0, the replay buffer, and the incoming classes. CVEs recur across runs, and results are never treated as independent CVE observations. The saved runs motivated the variants, so this analysis is exploratory and provides no independent confirmation or estimate of variation across V0 models or different class selections. Methods and fusion order are fixed before evaluating the saved outcomes.

## Output files

Everything generated by the analysis is scoped to `<experiment-root>/diagnostics/rcm_variants_c22`.

| Files | Contents |
|---|---|
| `analysis_config.json`, `discovered_runs.csv`, `validated_runs.csv`, `validation.json`, `artifact_availability.json`, `source_artifacts.json` | Settings, discovery, validation, compact hashes, input cache references and code versions |
| `centroid_classes.csv`, `centroids.npz` | Training counts, class definitions and corresponding raw and unit-length centroid vectors |
| `frozen_scores.csv.gz`, `rankings.csv.gz`, `fusion_trace.csv.gz` | Eligible scores and competitor identities, eight full orders and both deduplication traces |
| `discovery_curves.csv.gz`, `random_reference.csv.gz` | Full-resolution per-run results and expected random discovery |
| `named_budgets.csv`, `whole_curve.csv`, `per_cwe.csv` | Named-budget metrics, AUC and Budget@80%, and class and subtype metrics |
| `comparisons.csv`, `selection_changes.csv.gz`, `dominance_comparisons.csv`, `per_cwe_comparisons.csv` | Paired differences and overlap, exclusive CVEs and their types, dominance, and per-CWE gains/losses |
| `*_seed_summary.csv` | Means, sample SDs and defined seed counts of per-run and paired results |
| Eight PNG/HTML pairs and `findings.md` | Discovery and recall at 0–100% and 0–10%, subtype discovery, 5% paired differences, ablations, per-CWE gains/losses, and observed tradeoffs |

## CPU tests and synthetic demonstration

```bash
python -m pip install -r requirements-analysis.txt
python -m pytest -q -k 'not initialization and not interrupted and not offline_end_to_end'
python -m rcm.diagnostics.fixture --output work/rcm-variant-demo
python -m scripts.compare_rcm_variants \
  --experiment-root work/rcm-variant-demo --allow-synthetic-fixture
```

Use a new fixture destination each time. Fixture mode is explicitly limited to the repository’s synthetic saved-artifact format. The tests and demonstration exercise the full 72-evaluation path, with no model artifacts.
