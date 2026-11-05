# Budget sensitivity and class-level regression diagnostics

Uses the **existing** post-update `old_test_regressions.csv` (no training or GPU
required). The eligible population is restricted to original old-model-correct
held-out test cases. This prevents initially incorrect examples from diluting
the regression-testing denominator.

## Install and run

```bash
python -m pip install matplotlib
git pull origin feature/rcm-experiment-foundation
python -m pytest -q
python -m scripts.analyze_regressions \
  --regressions outputs/update_seed42/old_test_regressions.csv \
  --output-dir outputs/diagnostics_seed42
```

Produced reports:

- `budget_curve_full.png` and `.svg`: cumulative flip discovery across all
  budgets; gray diagonal is *expected* random discovery, not one sampled random run.
- `budget_curve_early.png` and `.svg`: zoom into the first 20% of tests.
- `budget_curves.csv`: each method's recall and precision at integer budgets.
- `budget_checkpoints.csv`: side-by-side comparisons at 1,2,5,10,15,20,30,
  40,50,60,80,100%, including RCM–softmax flip differences.
- `per_class_diagnostics.csv`: old CWE's originally correct test count,
  negative-flip count, conditional flip rate, share of all flips, mean RCM, and
  each method's flip discoveries with the **global** 10% budget.
- `negative_flips_by_cwe.png` and `.svg`: number of negative flips for each
  original CWE.
- `analysis_summary.json`: top classes by flip count and flip rate (rate ranking
  requires at least 20 originally correct tests), budget advantage regions, and
  observed error destination breakdown.

Class IDs come from the prepared data manifest. A zero-recall updated CWE may
have been poorly predicted *before* the update as well, so do not infer negative
flip counts from updated recall. Do not use post-update labels or outcomes to
set RCM scores or tune thresholds. Report the multiple comparison budgets
transparently as exploratory unless preregistered.

The evaluation is one seed/one model update; use paired uncertainty estimates
and independent updates before making generalizable claims.
