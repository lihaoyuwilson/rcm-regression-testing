# Experiment 3: RQ2 regression diagnosis (no retraining)

Questions: (1) does RCM's predicted incoming CWE match the *observed*
misclassification destination for old→new negative flips? (2) does class-average
pre-update risk track the subsequent conditional flip rate? (3) which regressions
did RCM miss under a global 10% test budget?

This reuses the original 25-class model and recomputes frozen embeddings for
8,446 incoming *training* descriptions and 11,338 old-class *test* descriptions
to retrieve the nearest **three** incoming centroids. It does not need the
updated 47-class checkpoint because the destination predictions are already in
`old_test_regressions.csv`.

## Execute

```bash
git pull origin feature/rcm-experiment-foundation
python -m pip install scipy
python -m pytest -q
caffeinate -i python -m scripts.experiment3_diagnosis \
  --data-dir data/processed/cve_25_22 \
  --old-model-dir outputs/old_cwe_seed42/best_model \
  --regressions outputs/update_seed42/old_test_regressions.csv \
  --output-dir outputs/experiment3_seed42 \
  --batch-size 16
```

Files:
- `diagnosis_summary.json`: incoming-destination Top-1/Top-3 accuracy,
  baselines derived from incoming class training frequency, expected uniform
  random baseline, Kendall tau and Spearman rho (25 old classes).
- `class_risk_association.csv`: mean pre-update RCM, conditional negative-flip
  rate and number of flips per old class.
- `missed_flip_examples.csv`: observed negative flips **outside** the global
  RCM Top-10% selection, including predicted Top-3 and observed destination,
  useful for manually inspecting CWE-77, CWE-94 and CWE-284 cases.

Top-1 must exactly match the saved pre-update culprit column; the script fails
rather than silently analyzing altered embeddings. Distinguish *destination
agreement* from causal debugging: an incorrect new prediction label is not
proof of which training samples or architecture change caused the failure.

Class correlations are exploratory with 25 aggregated classes. Original
CVE descriptions can be near-duplicates, and the observed examples come from
a single model update. No new model fits or post-hoc score recalibration are
performed.
