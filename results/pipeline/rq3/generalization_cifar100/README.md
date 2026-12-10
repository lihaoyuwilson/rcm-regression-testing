# Multi-seed summary

Seeds: [0, 1, 2]

## Key metrics (mean ± std across seeds)

| Metric | Value |
|---|---|
| old_acc_before | 0.755 ± 0.004 |
| old_acc_after | 0.544 ± 0.009 |
| new_acc | 0.929 ± 0.002 |
| negative_flip_rate | 0.223 ± 0.005 |
| auroc[margin_risk] | 0.843 ± 0.003 |
| auroc[feat_sim_new] | 0.809 ± 0.006 |
| auroc[clip_relmargin] | 0.732 ± 0.002 |
| auroc[feat_relmargin] | 0.895 ± 0.003 |
| auroc[random] | 0.494 ± 0.004 |
| incremental_value.model_a_auroc | 0.834 ± 0.001 |
| incremental_value.model_b_auroc | 0.875 ± 0.005 |
| incremental_value.diff | 0.042 ± 0.006 |
| class_level.spearman_rho | 0.592 ± 0.038 |
| recall@10%[margin_risk] | 0.265 ± 0.005 |
| recall@10%[feat_sim_new] | 0.248 ± 0.003 |
| recall@10%[feat_relmargin] | 0.307 ± 0.007 |

## Go / no-go criteria
| Criterion | Result |
|---|---|
| Signal exists (best embedding AUROC >= 0.65, CI excludes 0.5) | PASS (best=0.809) |
| Adds beyond margin (model B - model A AUROC >= 0.02, CI excludes 0) | PASS (diff=0.042) |
| Class level holds (Spearman rho>0.3,p<0.05, or same-superclass drop significant) | PASS (rho=0.592, p=0.000, mw_p=0.015) |
| Prioritization helps (best embedding recall@10% > margin_risk recall@10%) | FAIL (embed=0.248, margin=0.265) |
| [Pre-registered, confirmatory] feat_relmargin recall@10% > margin_risk recall@10%, CI excludes 0 | PASS (diff=0.042, ci_lo=0.032) |

If only the first criterion passes: "proximity is predictive but redundant with uncertainty."

Note: clip_sim_new is excluded from all evaluations above (per request); the function that computes it is kept in compute_predictors() for provenance. The pre-registered row is only a valid confirmatory test when run on seeds that were NOT used to discover the feat_relmargin recall@k pattern (i.e. seeds 3, 4, 5 — not 0, 1, 2).
