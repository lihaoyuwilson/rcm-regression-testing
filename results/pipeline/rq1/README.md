# RQ1: flip prioritization

## Seed 42 (22 incoming classes, 5% replay)

| run | method | Flip rate | Recall at 5% budget | APFD | AUROC |
|---|---|---|---|---|---|
| seed 42 | RCM | 8.4% | 44.2% | 0.832 | 0.863 |
| seed 42 | Extended RCM | 8.4% | 43.8% | 0.860 | 0.893 |
| seed 42 | Softmax margin | 8.4% | 36.3% | 0.895 | 0.931 |
| seed 42 | Hybrid: RCM + Softmax | 8.4% | 42.3% | 0.902 | 0.939 |
| seed 42 | Hybrid: Extended RCM + Softmax | 8.4% | 42.4% | 0.902 | 0.939 |
| seed 42 | Random | 8.4% | 3.3% | 0.490 | 0.489 |

## Update seeds 0, 21, 42 (mean ± SD)

| all_seeds | method | Flip rate | Recall at 5% budget | APFD | AUROC |
|---|---|---|---|---|---|
| 0, 21, 42 | RCM | 8.8% ± 0.4% | 43.2% ± 1.1% | 0.827 ± 0.004 | 0.859 ± 0.004 |
| 0, 21, 42 | Extended RCM | 8.8% ± 0.4% | 43.0% ± 1.5% | 0.858 ± 0.004 | 0.892 ± 0.002 |
| 0, 21, 42 | Softmax margin | 8.8% ± 0.4% | 36.0% ± 0.9% | 0.894 ± 0.002 | 0.931 ± 0.000 |
| 0, 21, 42 | Hybrid: RCM + Softmax | 8.8% ± 0.4% | 41.5% ± 1.4% | 0.898 ± 0.004 | 0.936 ± 0.002 |
| 0, 21, 42 | Hybrid: Extended RCM + Softmax | 8.8% ± 0.4% | 41.5% ± 1.5% | 0.898 ± 0.004 | 0.936 ± 0.002 |
| 0, 21, 42 | Random | 8.8% ± 0.4% | 3.4% ± 0.3% | 0.487 ± 0.003 | 0.486 ± 0.003 |

## Supplementary: recall by budget (seed 42)

| Budget | Tests | RCM | Softmax margin | Incoming similarity | Random |
|---|---|---|---|---|---|
| 1% | 104 | 10.6% | 9.3% | 6.9% | 0.6% |
| 2% | 207 | 20.9% | 17.8% | 10.4% | 1.4% |
| 5% | 517 | 44.2% | 36.3% | 24.0% | 3.3% |
| 10% | 1033 | 63.1% | 60.9% | 33.8% | 9.1% |
| 15% | 1550 | 69.7% | 73.8% | 51.3% | 13.5% |
| 20% | 2066 | 78.4% | 85.7% | 55.5% | 17.2% |
| 30% | 3099 | 81.8% | 96.0% | 58.2% | 28.1% |
| 40% | 4132 | 82.6% | 97.5% | 61.4% | 38.4% |
| 50% | 5165 | 84.4% | 98.2% | 71.4% | 48.9% |
| 60% | 6198 | 91.2% | 99.9% | 84.4% | 59.5% |
| 80% | 8264 | 96.4% | 100.0% | 93.4% | 80.3% |
| 100% | 10329 | 100.0% | 100.0% | 100.0% | 100.0% |

## Supplementary: removing the two largest flip classes (paired bootstrap 95% CI)

| Condition | Flips | RCM - Softmax Recall@5% | RCM - Softmax AUROC |
|---|---|---|---|
| all classes | 867 | +7.8 pp [+4.9, +10.4] | -0.068 [-0.085, -0.051] |
| exclude CWE-770 | 765 | +4.4 pp [+1.1, +7.4] | -0.087 [-0.105, -0.069] |
| exclude CWE-787 | 739 | +9.9 pp [+5.9, +12.9] | -0.080 [-0.098, -0.064] |
| exclude both | 637 | +5.3 pp [+2.0, +8.5] | -0.106 [-0.125, -0.087] |

## Supplementary: does RCM's closest incoming class name the destination?

On 775 flips into incoming classes:

| Predictor | Top-1 | Top-3 |
|---|---|---|
| RCM (closest incoming centroids) | **49.4%** | **76.6%** |
| Most frequent incoming classes in training | 16.6% | 35.7% |
| Uniform random | 4.5% | 13.6% |

