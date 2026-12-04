# Seeds and training settings

Every experiment shares the same foundation:

- **Dataset split:** one frozen split (split seed 42), checked against `results/pipeline/data_checksums.txt`.
- **V0 model:** one 25-class model trained with seed 42 (`outputs/old_cwe_seed42`).
- **Old-class test set:** the same tests and V0 predictions in every update run; `python -m rcm.pipeline evaluate` fails if any run differs.
- **Training recipe:** fp32, batch 8 x gradient accumulation 2 (effective 16), learning rate 2e-5, max length 256, 3 epochs (fresh training 10).

Each update run changes one factor from the base run (seed 42, 22 incoming classes, 5% replay, continuation from V0). All settings are in `configs/experiments.json`.

| Experiment | Update seeds | Levels |
|---|---|---|
| RQ1 ranking and RQ2 failure analysis | 42 | base run |
| RQ1 seed check | 0, 21, 42 | base run |
| RQ3 replay fraction | 42 | 1, 2.5, 5, 10% |
| RQ3 incoming classes | 42 (one subset per size, subset seed 42) | 3, 5, 8, 10, 15, 18, 22 |
| RQ3 training strategy | 42 | replay continuation, full-data continuation (100% replay), fresh training from CySecBERT |
| Robustness | all 14 runs above | |
| CIFAR-100 generalization | 0, 1, 2 | separate model and data |

Seeds 0 and 21 are Felix's original update seeds. The 3-class point and the two extra training strategies come from Sami's design, run with the same recipe and seed as everything else.

## Sami's Colab suite (cross-check, not in main)

Before the pipeline was unified, Sami's controlled suite ran 3/5/8/22 incoming classes and the three strategies with update seeds 43, 44, 45, in bf16 with batch 32 on a CUDA GPU. Its code and notebooks are on branch `khalayli/final-ranking-robustness`. Because it uses a different precision and batch size, it is reported only as an independent cross-check:
### Replication across both setups (22 incoming classes, 5% replay)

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
