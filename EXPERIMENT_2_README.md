# Experiment 2 — CWE Ablation and Paired Bootstrap

This is an **evaluation-only, post-hoc sensitivity analysis** of the completed
25→47 CWE seed-42 update. It does **not** retrain CySecBERT or modify the RCM
scores already saved before updating.

## Four conditions

1. All 25 original CWEs (reference).
2. Exclude CWE-770.
3. Exclude CWE-787.
4. Exclude both CWE-770 and CWE-787.

In each condition, restrict to old-model-correct old-class test cases **first**,
remove specified classes, and recompute RCM and softmax rankings among the
remaining cases. The eligible population and number of flips therefore change.
Compare methods **within** each condition and avoid comparing raw numbers of
flips discovered across conditions without noting different denominators.

## How to run

From your repository root, with `.venv` active:

```bash
git pull origin feature/rcm-experiment-foundation
python -m pytest -q
python -m scripts.experiment2_ablation \
  --regressions outputs/update_seed42/old_test_regressions.csv \
  --manifest data/processed/cve_25_22/manifest.json \
  --output-dir outputs/experiment2_seed42 \
  --bootstrap 500 --seed 3407
```

Outputs:

- `ablation_comparison.csv`: sample counts, negative flips, RCM/softmax AUROC,
  AP, Recall@5%, Recall@10%, Budget@80%, paired difference, and 95% percentile
  confidence intervals.
- `ablation_report.json`: full details and analysis qualifications.

**Primary interpretation:** does RCM minus softmax Recall@5% or Recall@10%
remain positive when excluding the two most favorable CWEs? A positive
difference means RCM discovers more of the remaining flips at equal budgets.
Confidence intervals crossing zero are compatible with no difference at this
sample size; intervals excluding zero do not establish generalization to other
model updates.

Bootstrap resamples each eligible CVE row with replacement using the **same
indices for both rankings**, so this is a paired comparison. Beware that CVE
records may share near-duplicate descriptions, in which case row independence
is questionable. Repeating the update with independent seeds and incoming
class sets remains necessary.

If the runtime becomes inconvenient, use `--bootstrap 200` for an exploratory
check, then `--bootstrap 1000` for a more stable reported interval.
