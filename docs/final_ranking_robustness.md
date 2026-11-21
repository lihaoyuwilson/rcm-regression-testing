# Final ranking robustness with saved artifacts

This CPU-only analysis closes the ranking stage before a separate prioritized-replay study. It uses the variant implementation at `6a047839640159f1735917ebe7aa332b4e03ec8c` as its base and reuses the existing deterministic RCM-first fusion. The c22 variant command and notebook remain available.

## Run

1. Open [the Colab notebook](https://colab.research.google.com/github/khalayli/rcm-regression-testing/blob/codex/final-ranking-robustness/notebooks/final_ranking_robustness_colab.ipynb) from the private GitHub repository. In Colab **Secrets**, grant the notebook access to a read-only GitHub token named `GITHUB_TOKEN`.
2. Choose a CPU runtime and select **Run all**. Authorize the Drive mount and Secrets access. The settings cell defaults to `/content/drive/MyDrive/rcm-experiments/rcm-all-bf16-b32-v1`. The notebook fetches the analysis branch, prints the resolved commit and environment, installs the analysis dependencies, and runs the CLI in a fresh interpreter.
3. Review the discovery table, report, and figures in Colab. The interactive HTML figures include Plotly locally and open offline.

From the repository root with the saved source mounted, the equivalent command is:

```bash
python -m pip install -r requirements-analysis.txt
python -B -m scripts.final_ranking_robustness \
  --experiment-root /content/drive/MyDrive/rcm-experiments/rcm-all-bf16-b32-v1
```

For an ambiguous condition, set `RUN_OVERRIDES` in Colab or pass `--settings settings.json` with a JSON object containing `experiment_root` and `run_overrides`. Override keys have the form `"3:replay_continuation:43"` and values are exact run-directory basenames. Every override goes through identity and compatibility validation.

Each invocation prints its output path under `<experiment-root>/diagnostics/final_ranking_robustness/attempt-*`. Earlier attempts and the existing `rcm_variants_c22` diagnostics are preserved. An incomplete attempt records its status and the exact paths or condition identities available. A wholly absent experiment root is reported by the CLI. Read scientific tables only from an attempt with `validation.json` marked `complete`.

## Design and checks

- The replay sweep uses 3, 5, 8, and 22 incoming classes. The strategy comparison uses the c22 replay, full-data continuation, and fresh-training results. Each group uses seeds 43, 44, and 45. The shared c22 replay reference is evaluated once, for 18 unique runs and 144 observed method–run evaluations.
- The reader uses the suite's resolved metadata, saved replay IDs, content-addressed split snapshot with train/validation/test CSVs, four subset score caches and their referenced V0 embedding caches, and per-run identity, active manifest, metrics, regression CSV, and completion marker. Model weights, original downloads and training checkpoints are unnecessary. The original split snapshot is required to prove centroid input membership. The paths follow recorded content identities, so the experiment can be relocated as one directory.
- Centroids mean-pool original training vectors and use L2 normalization for cosine. Saved V0 predictions and Softmax risk are checked against the cache. The analysis reproduces A, B, original RCM and the incoming culprit with the existing numeric tolerances and exact culprit check. It verifies the active/original mappings, identical old and replay inputs, common provenance and unchanged training settings within each strategy.
- One complete ranking per method and incoming count is frozen before parsing V1 outcomes. Both hybrids start with their RCM list and alternate unique picks with Softmax. Scalar ties use ascending CVE ID. Nearest-centroid ties use ascending active label. Actual training rows and incoming manifests determine the nesting checks. Shared inputs support the Softmax and old-margin invariance checks and the A and RCM3 monotonicity checks.
- Recall at the named 5% budget is primary. The named 1, 2, 5, 10, 15, 20, 30, 50 and 100% cutoffs use `min(N, ceil(N * pct / 100))` over eligible old tests. Dense curves give every integer prefix for the overall population and regression subtypes. Per-CWE tables give support and discovery at named budgets from those same prefixes. Analytical random outputs give the expected discovery curve and where that expectation crosses each target.
- The nine within-run differences use matched testing costs. Replay count differences are paired by update seed against the c22 replay reference. Group summaries retain individual results, arithmetic means, sample SD, and defined-run counts. Sample SD describes seed variation. Blank CSV values and null JSON values denote undefined metrics. The output includes no bootstrap intervals.

## Outputs

| Artifacts | Contents |
|---|---|
| `analysis_config.json`, `discovered_runs.csv`, `discovered_caches.csv`, `artifact_availability.json`, `validated_runs.csv`, `source_artifacts.json`, `validation.json` | Fixed settings, expected and found artifacts, validation status, SHA-256 and environment provenance |
| `centroid_classes.csv`, `centroids.npz`, `frozen_scores.csv.gz`, `rankings.csv.gz`, `fusion_trace.csv.gz` | Training support, raw and normalized centroid vectors, eligible scores and both deterministic fusion traces |
| `discovery_curves.csv.gz`, `random_reference.csv.gz`, `named_budgets.csv`, `whole_curve.csv`, `per_cwe.csv.gz` | Dense curves, matched cutoffs, precision, recall, AUC, 50/80/90/95% recall targets and CWE support |
| `comparisons.csv`, `selection_changes.csv.gz`, `per_cwe_comparisons.csv.gz`, `dominance_comparisons.csv`, `expanded_cwe_concentration.csv`, `old_margin_agreement.csv`, `nesting_checks.csv` | Paired differences, gained/lost CVEs, new non-regressions, CWE and subtype composition, rank/set agreement and nesting |
| `*_seed_summary.csv[.gz]`, `paired_replay_count_effects.csv` | Condition-specific seed summaries and same-seed count contrasts |
| Eleven PNG/HTML pairs, `findings.md`, `ranking_handoff.json` | Full and early curves, count sweep, tradeoffs, diagnostics and a handoff with no replay IDs |

The findings describe these reused exploratory outcomes and an 80%-recall testing target. The frozen primary is `rcm2_softmax`. The fixed challenger is `rcm3_softmax`. Testing-budget percentages do not establish replay fractions or replay effectiveness. Test CVE IDs must never enter replay training. Scoring and eligibility for the old TRAINING pool belong to the separate prioritized-replay study.

## Offline demonstration

```bash
python -m rcm.diagnostics.final_ranking_fixture --output work/final-ranking-demo
python -B -m scripts.final_ranking_robustness \
  --experiment-root work/final-ranking-demo --allow-synthetic-fixture
python -m pytest -q tests/test_final_ranking_robustness.py tests/test_ranking_variants.py
```

Use an empty fixture destination. This demonstration exercises the complete analysis with synthetic split snapshots, embeddings and outcomes, without model imports, inference, training, or downloads.
