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

## Earlier seeds (not part of the results)

Before the pipeline was unified, Sami's controlled suite also ran update seeds 43, 44 and 45 in bf16 with batch 32 on Colab. Those conditions are reproduced here in the shared recipe (seeds 0, 21, 42 and the seed-42 factor runs), so the seed 43-45 runs are not reported. Their code stays on branch `khalayli/final-ranking-robustness`.
