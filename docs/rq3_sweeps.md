# RQ3: sensitivity sweeps

Contribution: Felix. These sweeps ask whether RCM's ranking advantage holds when the update itself changes. Every sweep keeps the frozen pre-update scores of the old test cohort fixed and only varies the update. The comparison scripts check this and stop if the old test cohort, pre-update scores or fixed training settings differ between runs.

All commands run from the repository root and assume the core seed-42 pipeline in the README has already produced `outputs/old_cwe_seed42`, `outputs/preupdate_seed42`, `outputs/update_seed42` and `data/processed/cve_25_22`. Training runs need a GPU; the comparison steps are CPU-only and read saved outputs.

All RQ3 runs use the training recipe of the seed-42 core update (fp32, batch 8 × 2, 3 epochs, 5% random replay unless the factor changes it). The seed comparison uses update seeds **0, 21 and 42**. Each factor sweep uses **seed 42** and changes one factor relative to the base cell: 22 incoming classes, 5% replay, continuation from V0. The run layout is defined in `rcm/workflows/rq3_runs.py`.

| Factor | Levels | Seeds | Script |
|---|---|---|---|
| Update seed | 0, 21, 42 | 0, 21, 42 | `scripts.train` |
| Replay fraction | 1, 2.5, 5, 10% | 42 | `scripts.sweep_replay` |
| Incoming classes | 3, 5, 8, 10, 15, 18, and 22 (base cell) | 42 | `scripts.sweep_incoming` |
| Training strategy | replay continuation, full-data continuation, fresh training | 42 | `scripts.sweep_strategy` |

The 3-class point and the training-strategy factor come from Sami's controlled suite. Here they run inside Felix's pipeline, with seed 42 and the same recipe, so they are directly comparable with the other seed-42 runs. Sami's own suite runs (bf16, seeds 43–45) stay as an independent cross-check. Every sweep script takes `--seeds` to add more seeds later.

## Update seeds

```bash
for s in 0 21; do
  python -m scripts.train --stage update \
    --old-model-dir outputs/old_cwe_seed42/best_model \
    --preupdate-csv outputs/preupdate_seed42/preupdate_scores.csv \
    --output-dir outputs/update_seed$s --seed $s --replay-fraction 0.05
done
python -m scripts.analyze --experiment seeds   # default: outputs/update_seed{0,21,42}
```

Outputs in `outputs/rq3_seed_comparison/`: `per_seed_metrics.csv`, `paired_differences.csv` (RCM minus Softmax), `aggregate_metrics.csv` (mean and sample SD), `flip_discovery.png`, `ranking_by_seed.png`.

## Replay fraction

```bash
python -m scripts.sweep_replay --plan          # list runs; seed 42 x 1/2.5/5/10%
python -m scripts.sweep_replay                 # skips completed runs
python -m scripts.analyze --experiment replay
```

## Number of incoming classes

```bash
python -m scripts.sweep_incoming --plan        # the sampled CWE subsets and which seeds are done
python -m scripts.sweep_incoming               # sizes 3 5 8 10 15 18, subset seed 42, update seed 42
python -m scripts.analyze --experiment incoming
```

Each size uses one random subset of the 22 incoming CWEs (subset seed 42), the same for every update seed. A subset's data and pre-update scores live in `outputs/incoming_<size>_subsetseed42_<n>/`, with the seed-42 update in `update/` (any extra seeds go in `update_seed<s>/`).

Each sweep comparison (`replay`, `incoming`, `strategy`) writes to `outputs/rq3_<factor>_comparison/`: `runs.csv` (flips, flip rate and accuracy per level and seed), `ranking_metrics.csv` (per method, level and seed), `paired_differences.csv` (RCM minus Softmax per seed), `aggregate_metrics.csv` (mean, and sample SD when there is more than one seed) and `<factor>_comparison.png`. The incoming comparison also writes `candidates.csv` (the CWEs in each subset) and `change_correlation.json` (Kendall τ-b of mean pre-update RCM vs flip rate). Every comparison stops if any run used a different old-class test cohort.

## Training strategy

```bash
python -m scripts.sweep_strategy --plan
python -m scripts.sweep_strategy               # full data: V0 + all training data, 3 epochs; fresh: pretrained CySecBERT, all data, 10 epochs
python -m scripts.analyze --experiment strategy
```

Fresh training starts from the original pretrained encoder (`--init pretrained`) with a new head over all 47 classes, so nothing is carried over from V0. Interrupted runs resume from their last epoch checkpoint.

## Status

The sweep results and figures are not yet committed to the repository. Commit the small CSV/JSON/PNG outputs (not checkpoints or data) under `results/` so the presentation numbers can be checked without retraining.
