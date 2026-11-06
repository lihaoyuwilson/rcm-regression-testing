# Experiment 4 — Investigate what RCM measures and where it fails

## Objective

Analyze the *existing* seed-42 25→47 CWE update, without retraining or
recomputing embeddings. All scores were computed with the frozen old model.

Three components:

1. **Decomposition:** compare RCM (A−B), incoming similarity A, own-class
   distance −B, and old-model softmax margin risk, using AUROC, AP, Recall@5%
   and Recall@10%.
2. **Regression pathway:** distinguish 743 old→incoming flips and 75 old→old
   flips. For subtype-specific AUROC/AP, each subtype is compared against
   *unchanged originally correct old examples*; the competing flip type is
   excluded. For operational test budgets, use the entire 10,321 eligible
   sample population and count discoveries of both subtypes under one
   method-specific global selection.
3. **Missed cases:** inspect score components and RCM vs softmax global rank
   for flipped examples RCM misses at the global 10% testing budget. Focus
   CWE-77, CWE-94 and CWE-284, plus CWE-770 and CWE-787 for comparison.

## Run on your Mac

```bash
git pull origin feature/rcm-experiment-foundation
python -m pytest -q
python -m scripts.experiment4_mechanism \
  --regressions outputs/update_seed42/old_test_regressions.csv \
  --manifest data/processed/cve_25_22/manifest.json \
  --output-dir outputs/experiment4_seed42
```

No ML checkpoint or GPU is needed.

Outputs:
- `mechanism_summary.json`: full decomposition and subtype metrics.
- `global_budget_by_regression_type.csv`: subtype discoveries at 1%, 5%, 10%, 20%.
- `score_distributions.csv`: means and quantiles of four scores across unchanged,
  old→incoming and old→old groups.
- `missed_flip_cases.csv`: missed top-10% RCM flips and score/rank diagnostic columns.
- `focus_cwe_missed_cases.csv`: subset of missed flips in the five focus classes
  (created only if such records exist).

Interpretation cautions: score decomposition is observational, not a causal
intervention. Subtype-specific ranking metrics are **not** the same as
operational discoveries at a common global testing budget. Selection of focus
CWEs is post hoc, and the observed 818 flips cannot be used for tuning a new
method and reporting its performance on the same cases as independent evidence.
