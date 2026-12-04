# Seeds and training settings by analysis

Every analysis in this repository shares the same foundation:

- **Dataset split:** one frozen split (`data_split_seed` 42), checked by `scripts/reproduce.sh` against `results/reproduced/data_checksums.txt`.
- **V0 model:** one 25-class model trained with seed 42 (`outputs/old_cwe_seed42`).
- **Old-class test set:** the same test IDs in every update run. The `consistency` stage of `scripts/reproduce.sh` fails if any run differs.

What differs between analyses is only the **update step** (25 → 47 classes): its random seed, and in the controlled suite, its precision and batch size.

| Analysis | Owner | Update seeds | Precision | Batch × grad. accum. | Epochs |
|---|---|---|---|---|---|
| RQ1 ranking, APFD; RQ2 failure grouping | Ariful | 42 | fp32 | 8 × 2 (16) | 3 |
| RQ3 seed comparison | Felix | 0, 21, 42 | fp32 | 8 × 2 (16) | 3 |
| RQ3 replay-fraction sweep (1, 2.5, 5, 10%) | Felix | 42 | fp32 | 8 × 2 (16) | 3 |
| RQ3 incoming-class sweep (3, 5, 8, 10, 15, 18, 22) | Felix, plus Sami's 3-class point | 42 (subset seed 42) | fp32 | 8 × 2 (16) | 3 |
| RQ3 training strategy (replay, full data, fresh) | Sami's design, Felix's recipe | 42 | fp32 | 8 × 2 (16) | 3, fresh 10 |
| Controlled suite (3/5/8/22 classes; replay, full-data, fresh), cross-check | Sami | 43, 44, 45 | bf16 (CUDA) | 32 × 1 (32) | 3, fresh 10 |
| Final ranking robustness | Sami | 43, 44, 45 (reads the suite) | n/a | n/a | n/a |

## Reading results across analyses

- Seed 42 is the single, detailed run behind RQ1 and RQ2. Its numbers are not expected to equal any one suite seed.
- The suite's "c22 replay" condition is the closest match to the seed-42 update, but it uses a different seed, precision and effective batch size. Compare the two as separate recipes, not as the same run with a different seed.
- RQ1 and RQ2 use seed 42. The RQ3 seed comparison uses seeds 0, 21 and 42. The RQ3 factor sweeps (replay fraction, incoming classes, training strategy) use seed 42 with the same recipe, so each changes one factor relative to the RQ1/RQ2 run. Sami's suite (seeds 43–45, bf16) is reported as an independent cross-check in a different precision.
- Multi-seed claims (mean ± SD) should still name the seed set they come from.

## Replication across both setups (22 incoming classes, 5% replay)

From the from-scratch reproduction (Mac runs in fp32, Colab suite runs in bf16):

| Update seed | Setup | Flips | Recall@5% RCM | Recall@5% Softmax |
|---|---|---|---|---|
| 0 | fp32, batch 16 | 956 | 42.1% | 34.9% |
| 21 | fp32, batch 16 | 891 | 43.4% | 36.7% |
| 42 | fp32, batch 16 | 867 | 44.2% | 36.3% |
| 43 | bf16, batch 32 | 862 | 44.3% | 37.0% |
| 44 | bf16, batch 32 | 872 | 42.4% | 36.9% |
| 45 | bf16, batch 32 | 875 | 44.1% | 36.7% |
| **Mean of 6** | | **887** | **43.4%** | **36.4%** |

RCM finds more flips than Softmax at a 5% budget in all six runs, by about 7 percentage points on average. The precision and batch-size difference does not change that result.
