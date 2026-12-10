# RQ3: robustness to update conditions and generalization

## Replay fraction (22 incoming classes, seed 42)

| replay_fraction | method | Flip rate | Recall at 5% budget | APFD | AUROC |
|---|---|---|---|---|---|
| 1% | RCM | 14.2% | 32.7% | 0.775 | 0.821 |
| 1% | Extended RCM | 14.2% | 32.0% | 0.797 | 0.846 |
| 1% | Softmax margin | 14.2% | 26.7% | 0.861 | 0.920 |
| 1% | Hybrid: RCM + Softmax | 14.2% | 29.5% | 0.855 | 0.913 |
| 1% | Hybrid: Extended RCM + Softmax | 14.2% | 29.4% | 0.855 | 0.914 |
| 1% | Random | 14.2% | 3.3% | 0.486 | 0.484 |
| 2.5% | RCM | 11.3% | 39.0% | 0.816 | 0.856 |
| 2.5% | Extended RCM | 11.3% | 38.0% | 0.843 | 0.886 |
| 2.5% | Softmax margin | 11.3% | 31.1% | 0.887 | 0.936 |
| 2.5% | Hybrid: RCM + Softmax | 11.3% | 34.8% | 0.893 | 0.943 |
| 2.5% | Hybrid: Extended RCM + Softmax | 11.3% | 34.9% | 0.893 | 0.943 |
| 2.5% | Random | 11.3% | 3.4% | 0.483 | 0.481 |
| 5% | RCM | 8.4% | 44.2% | 0.832 | 0.863 |
| 5% | Extended RCM | 8.4% | 43.8% | 0.860 | 0.893 |
| 5% | Softmax margin | 8.4% | 36.3% | 0.895 | 0.931 |
| 5% | Hybrid: RCM + Softmax | 8.4% | 42.3% | 0.902 | 0.939 |
| 5% | Hybrid: Extended RCM + Softmax | 8.4% | 42.4% | 0.902 | 0.939 |
| 5% | Random | 8.4% | 3.3% | 0.490 | 0.489 |
| 10% | RCM | 6.6% | 47.0% | 0.848 | 0.872 |
| 10% | Extended RCM | 6.6% | 46.7% | 0.879 | 0.905 |
| 10% | Softmax margin | 6.6% | 42.0% | 0.905 | 0.934 |
| 10% | Hybrid: RCM + Softmax | 6.6% | 47.7% | 0.913 | 0.942 |
| 10% | Hybrid: Extended RCM + Softmax | 6.6% | 47.7% | 0.913 | 0.942 |
| 10% | Random | 6.6% | 3.7% | 0.483 | 0.482 |

## Number of incoming classes (5% replay, seed 42)

| incoming | method | Flip rate | Recall at 5% budget | APFD | AUROC |
|---|---|---|---|---|---|
| 3 | RCM | 3.4% | 58.3% | 0.825 | 0.837 |
| 3 | Extended RCM | 3.4% | 66.8% | 0.942 | 0.958 |
| 3 | Softmax margin | 3.4% | 63.4% | 0.951 | 0.967 |
| 3 | Hybrid: RCM + Softmax | 3.4% | 70.7% | 0.954 | 0.970 |
| 3 | Hybrid: Extended RCM + Softmax | 3.4% | 69.6% | 0.954 | 0.970 |
| 3 | Random | 3.4% | 4.2% | 0.493 | 0.493 |
| 5 | RCM | 3.0% | 50.2% | 0.767 | 0.776 |
| 5 | Extended RCM | 3.0% | 64.2% | 0.875 | 0.887 |
| 5 | Softmax margin | 3.0% | 63.6% | 0.923 | 0.936 |
| 5 | Hybrid: RCM + Softmax | 3.0% | 70.9% | 0.933 | 0.946 |
| 5 | Hybrid: Extended RCM + Softmax | 3.0% | 71.2% | 0.934 | 0.948 |
| 5 | Random | 3.0% | 3.5% | 0.492 | 0.491 |
| 8 | RCM | 4.5% | 45.1% | 0.886 | 0.904 |
| 8 | Extended RCM | 4.5% | 48.3% | 0.907 | 0.927 |
| 8 | Softmax margin | 4.5% | 53.2% | 0.914 | 0.934 |
| 8 | Hybrid: RCM + Softmax | 4.5% | 57.9% | 0.930 | 0.951 |
| 8 | Hybrid: Extended RCM + Softmax | 4.5% | 59.7% | 0.931 | 0.951 |
| 8 | Random | 4.5% | 4.1% | 0.492 | 0.492 |
| 10 | RCM | 4.5% | 56.6% | 0.828 | 0.843 |
| 10 | Extended RCM | 4.5% | 57.0% | 0.883 | 0.901 |
| 10 | Softmax margin | 4.5% | 56.4% | 0.935 | 0.956 |
| 10 | Hybrid: RCM + Softmax | 4.5% | 62.6% | 0.937 | 0.958 |
| 10 | Hybrid: Extended RCM + Softmax | 4.5% | 62.0% | 0.938 | 0.958 |
| 10 | Random | 4.5% | 3.0% | 0.480 | 0.479 |
| 15 | RCM | 8.2% | 43.9% | 0.828 | 0.857 |
| 15 | Extended RCM | 8.2% | 42.3% | 0.857 | 0.888 |
| 15 | Softmax margin | 8.2% | 37.2% | 0.903 | 0.939 |
| 15 | Hybrid: RCM + Softmax | 8.2% | 42.5% | 0.911 | 0.947 |
| 15 | Hybrid: Extended RCM + Softmax | 8.2% | 41.9% | 0.911 | 0.947 |
| 15 | Random | 8.2% | 3.3% | 0.486 | 0.484 |
| 18 | RCM | 8.4% | 42.7% | 0.834 | 0.864 |
| 18 | Extended RCM | 8.4% | 42.6% | 0.857 | 0.889 |
| 18 | Softmax margin | 8.4% | 37.7% | 0.899 | 0.936 |
| 18 | Hybrid: RCM + Softmax | 8.4% | 42.2% | 0.901 | 0.938 |
| 18 | Hybrid: Extended RCM + Softmax | 8.4% | 42.2% | 0.901 | 0.938 |
| 18 | Random | 8.4% | 3.7% | 0.487 | 0.486 |
| 22 | RCM | 8.4% | 44.2% | 0.832 | 0.863 |
| 22 | Extended RCM | 8.4% | 43.8% | 0.860 | 0.893 |
| 22 | Softmax margin | 8.4% | 36.3% | 0.895 | 0.931 |
| 22 | Hybrid: RCM + Softmax | 8.4% | 42.3% | 0.902 | 0.939 |
| 22 | Hybrid: Extended RCM + Softmax | 8.4% | 42.4% | 0.902 | 0.939 |
| 22 | Random | 8.4% | 3.3% | 0.490 | 0.489 |

## Training strategy (22 incoming classes, seed 42)

| strategy | method | Flip rate | Recall at 5% budget | APFD | AUROC |
|---|---|---|---|---|---|
| replay_continuation | RCM | 8.4% | 44.2% | 0.832 | 0.863 |
| replay_continuation | Extended RCM | 8.4% | 43.8% | 0.860 | 0.893 |
| replay_continuation | Softmax margin | 8.4% | 36.3% | 0.895 | 0.931 |
| replay_continuation | Hybrid: RCM + Softmax | 8.4% | 42.3% | 0.902 | 0.939 |
| replay_continuation | Hybrid: Extended RCM + Softmax | 8.4% | 42.4% | 0.902 | 0.939 |
| replay_continuation | Random | 8.4% | 3.3% | 0.490 | 0.489 |
| full_data_continuation | RCM | 2.1% | 58.8% | 0.849 | 0.857 |
| full_data_continuation | Extended RCM | 2.1% | 64.3% | 0.912 | 0.921 |
| full_data_continuation | Softmax margin | 2.1% | 68.3% | 0.946 | 0.955 |
| full_data_continuation | Hybrid: RCM + Softmax | 2.1% | 73.3% | 0.950 | 0.960 |
| full_data_continuation | Hybrid: Extended RCM + Softmax | 2.1% | 74.7% | 0.950 | 0.960 |
| full_data_continuation | Random | 2.1% | 3.6% | 0.500 | 0.500 |
| fresh_training | RCM | 3.2% | 46.8% | 0.777 | 0.786 |
| fresh_training | Extended RCM | 3.2% | 48.9% | 0.860 | 0.871 |
| fresh_training | Softmax margin | 3.2% | 56.8% | 0.935 | 0.949 |
| fresh_training | Hybrid: RCM + Softmax | 3.2% | 56.5% | 0.932 | 0.946 |
| fresh_training | Hybrid: Extended RCM + Softmax | 3.2% | 57.4% | 0.932 | 0.946 |
| fresh_training | Random | 3.2% | 5.2% | 0.515 | 0.515 |

Mean pre-update RCM vs flip rate across incoming-class runs: Kendall tau-b = 0.6190476190476191, p = 0.06904761904761905 (7 runs)

## Robustness: method differences across all runs

Paired differences on each of the 14 runs (seeds 0/21/42 and every seed-42 condition); wins = runs where the first method is better.

| Comparison | Runs | Recall@5% diff (mean) | wins | APFD diff (mean) | wins | AUROC diff (mean) | wins |
|---|---|---|---|---|---|---|---|
| Hybrid: RCM + Softmax minus Softmax margin | 14 | +4.9% | 13 | +0.004 | 12 | +0.005 | 12 |
| Hybrid: RCM + Softmax minus RCM | 14 | +4.5% | 7 | +0.092 | 14 | +0.098 | 14 |
| RCM minus Softmax margin | 14 | +0.4% | 9 | -0.087 | 0 | -0.093 | 0 |
| Hybrid: Extended RCM + Softmax minus Hybrid: RCM + Softmax | 14 | +0.1% | 6 | +0.000 | 12 | +0.000 | 12 |
| Extended RCM minus RCM | 14 | +2.1% | 7 | +0.048 | 14 | +0.050 | 14 |

## Uncertainty: paired bootstrap 95% confidence intervals per run

Each run's eligible tests resampled with replacement 1000 times (seed 3407); both methods are scored on the same resample. Recall@5% in percentage points. ns = the interval includes 0. These intervals cover test-set sampling only, not training randomness.

**Hybrid: RCM + Softmax minus Softmax margin**

| Run | Recall@5% (pp) | APFD | AUROC |
|---|---|---|---|
| seed 0, 22 new classes, 5% replay, replay continuation | +5.0 [+2.9, +6.6] | +0.002 [-0.001, +0.007] ns | +0.003 [-0.001, +0.007] ns |
| seed 21, 22 new classes, 5% replay, replay continuation | +5.6 [+3.5, +7.3] | +0.003 [-0.002, +0.008] ns | +0.003 [-0.002, +0.008] ns |
| seed 42, 22 new classes, 5% replay, replay continuation | +6.0 [+3.8, +7.9] | +0.007 [+0.003, +0.012] | +0.008 [+0.003, +0.013] |
| seed 42, 22 new classes, 1% replay, replay continuation | +2.9 [+1.7, +3.9] | -0.006 [-0.010, -0.002] | -0.007 [-0.012, -0.002] |
| seed 42, 22 new classes, 2.5% replay, replay continuation | +3.7 [+2.1, +4.9] | +0.006 [+0.002, +0.010] | +0.007 [+0.003, +0.011] |
| seed 42, 22 new classes, 10% replay, replay continuation | +5.7 [+3.1, +8.1] | +0.007 [+0.003, +0.012] | +0.008 [+0.003, +0.013] |
| seed 42, 3 new classes, 5% replay, replay continuation | +7.3 [+2.9, +11.3] | +0.003 [-0.001, +0.009] ns | +0.003 [-0.001, +0.009] ns |
| seed 42, 5 new classes, 5% replay, replay continuation | +7.3 [+2.4, +11.1] | +0.010 [-0.003, +0.023] ns | +0.010 [-0.003, +0.024] ns |
| seed 42, 8 new classes, 5% replay, replay continuation | +4.7 [+0.7, +8.5] | +0.016 [+0.010, +0.023] | +0.017 [+0.010, +0.024] |
| seed 42, 10 new classes, 5% replay, replay continuation | +6.3 [+1.5, +9.3] | +0.002 [-0.003, +0.008] ns | +0.002 [-0.003, +0.008] ns |
| seed 42, 15 new classes, 5% replay, replay continuation | +5.2 [+2.8, +6.9] | +0.007 [+0.003, +0.012] | +0.008 [+0.003, +0.013] |
| seed 42, 18 new classes, 5% replay, replay continuation | +4.5 [+2.2, +6.5] | +0.002 [-0.003, +0.006] ns | +0.002 [-0.003, +0.007] ns |
| seed 42, 22 new classes, 100% replay, full data continuation | +5.0 [+0.9, +10.8] | +0.004 [-0.002, +0.011] ns | +0.005 [-0.002, +0.011] ns |
| seed 42, 22 new classes, 100% replay, fresh training | -0.3 [-4.8, +4.3] ns | -0.003 [-0.009, +0.002] ns | -0.003 [-0.009, +0.002] ns |

**RCM minus Softmax margin**

| Run | Recall@5% (pp) | APFD | AUROC |
|---|---|---|---|
| seed 0, 22 new classes, 5% replay, replay continuation | +7.1 [+4.3, +9.7] | -0.066 [-0.079, -0.053] | -0.072 [-0.087, -0.058] |
| seed 21, 22 new classes, 5% replay, replay continuation | +6.7 [+3.7, +9.2] | -0.070 [-0.085, -0.056] | -0.077 [-0.094, -0.061] |
| seed 42, 22 new classes, 5% replay, replay continuation | +7.8 [+4.7, +10.2] | -0.062 [-0.078, -0.048] | -0.068 [-0.085, -0.052] |
| seed 42, 22 new classes, 1% replay, replay continuation | +6.1 [+4.4, +7.4] | -0.086 [-0.097, -0.074] | -0.100 [-0.113, -0.086] |
| seed 42, 22 new classes, 2.5% replay, replay continuation | +7.9 [+5.4, +9.4] | -0.071 [-0.083, -0.059] | -0.080 [-0.094, -0.067] |
| seed 42, 22 new classes, 10% replay, replay continuation | +5.0 [+0.9, +8.1] | -0.058 [-0.074, -0.042] | -0.062 [-0.079, -0.045] |
| seed 42, 3 new classes, 5% replay, replay continuation | -5.1 [-11.0, +0.9] ns | -0.126 [-0.153, -0.099] | -0.130 [-0.159, -0.102] |
| seed 42, 5 new classes, 5% replay, replay continuation | -13.4 [-20.4, -6.5] | -0.156 [-0.188, -0.123] | -0.160 [-0.194, -0.127] |
| seed 42, 8 new classes, 5% replay, replay continuation | -8.2 [-14.5, -3.4] | -0.029 [-0.043, -0.014] | -0.030 [-0.045, -0.015] |
| seed 42, 10 new classes, 5% replay, replay continuation | +0.2 [-5.0, +4.4] ns | -0.107 [-0.128, -0.085] | -0.112 [-0.134, -0.089] |
| seed 42, 15 new classes, 5% replay, replay continuation | +6.6 [+3.4, +9.1] | -0.075 [-0.091, -0.061] | -0.082 [-0.099, -0.067] |
| seed 42, 18 new classes, 5% replay, replay continuation | +5.0 [+2.1, +7.9] | -0.066 [-0.080, -0.052] | -0.071 [-0.087, -0.057] |
| seed 42, 22 new classes, 100% replay, full data continuation | -9.5 [-16.9, -0.9] | -0.096 [-0.128, -0.065] | -0.098 [-0.131, -0.066] |
| seed 42, 22 new classes, 100% replay, fresh training | -10.0 [-17.0, -3.3] | -0.158 [-0.189, -0.126] | -0.163 [-0.195, -0.131] |

**Hybrid: Extended RCM + Softmax minus Softmax margin**

| Run | Recall@5% (pp) | APFD | AUROC |
|---|---|---|---|
| seed 0, 22 new classes, 5% replay, replay continuation | +4.8 [+2.8, +6.5] | +0.003 [-0.001, +0.007] ns | +0.003 [-0.001, +0.007] ns |
| seed 21, 22 new classes, 5% replay, replay continuation | +5.6 [+3.5, +7.3] | +0.003 [-0.002, +0.008] ns | +0.003 [-0.002, +0.008] ns |
| seed 42, 22 new classes, 5% replay, replay continuation | +6.1 [+4.0, +7.8] | +0.007 [+0.003, +0.012] | +0.008 [+0.003, +0.013] |
| seed 42, 22 new classes, 1% replay, replay continuation | +2.7 [+1.7, +3.8] | -0.006 [-0.010, -0.001] | -0.007 [-0.011, -0.002] |
| seed 42, 22 new classes, 2.5% replay, replay continuation | +3.8 [+2.2, +4.8] | +0.006 [+0.002, +0.010] | +0.007 [+0.003, +0.011] |
| seed 42, 22 new classes, 10% replay, replay continuation | +5.7 [+3.0, +7.9] | +0.007 [+0.003, +0.012] | +0.008 [+0.003, +0.013] |
| seed 42, 3 new classes, 5% replay, replay continuation | +6.2 [+2.8, +10.5] | +0.003 [-0.001, +0.008] ns | +0.003 [-0.001, +0.008] ns |
| seed 42, 5 new classes, 5% replay, replay continuation | +7.7 [+3.6, +11.4] | +0.011 [-0.001, +0.024] ns | +0.011 [-0.001, +0.024] ns |
| seed 42, 8 new classes, 5% replay, replay continuation | +6.4 [+1.8, +9.0] | +0.017 [+0.011, +0.024] | +0.018 [+0.011, +0.025] |
| seed 42, 10 new classes, 5% replay, replay continuation | +5.6 [+1.7, +8.6] | +0.002 [-0.003, +0.008] ns | +0.003 [-0.003, +0.009] ns |
| seed 42, 15 new classes, 5% replay, replay continuation | +4.6 [+2.6, +6.4] | +0.008 [+0.003, +0.012] | +0.008 [+0.004, +0.013] |
| seed 42, 18 new classes, 5% replay, replay continuation | +4.5 [+2.3, +6.3] | +0.002 [-0.002, +0.006] ns | +0.002 [-0.003, +0.007] ns |
| seed 42, 22 new classes, 100% replay, full data continuation | +6.3 [+1.6, +11.1] | +0.005 [-0.002, +0.011] ns | +0.005 [-0.002, +0.011] ns |
| seed 42, 22 new classes, 100% replay, fresh training | +0.6 [-4.4, +4.4] ns | -0.003 [-0.008, +0.002] ns | -0.003 [-0.008, +0.002] ns |

## Generalization: CIFAR-100 (Leo)

### Multi-seed summary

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

