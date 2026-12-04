# RQ3: sensitivity sweeps

Contribution: Felix. These sweeps ask whether RCM's ranking advantage holds when the update itself changes. Every sweep keeps the frozen pre-update scores of the old test cohort fixed and only varies the update. The comparison scripts check this and stop if the old test cohort, pre-update scores or fixed training settings differ between runs.

All commands run from the repository root and assume the core seed-42 pipeline in the README has already produced `outputs/old_cwe_seed42`, `outputs/preupdate_seed42`, `outputs/update_seed42` and `data/processed/cve_25_22`. Training runs need a GPU; the comparison steps are CPU-only and read saved outputs.

## Update seeds

Train additional updates with the same settings and different seeds, then compare:

```bash
for s in 43 44 45; do
  python -m scripts.train --stage update \
    --old-model-dir outputs/old_cwe_seed42/best_model \
    --preupdate-csv outputs/preupdate_seed42/preupdate_scores.csv \
    --output-dir outputs/update_seed$s --seed $s --replay-fraction 0.05
done
python -m scripts.analyze --experiment seeds   # default: outputs/update_seed{43,44,45}
```

Outputs in `outputs/rq3_seed_comparison/`: `per_seed_metrics.csv`, `paired_differences.csv` (RCM minus Softmax), `aggregate_metrics.csv` (mean and sample SD), `flip_discovery.png`, `ranking_by_seed.png`.

## Replay fraction

```bash
python -m scripts.sweep_replay                 # 1%, 2.5%, 5% (reuses update_seed42), 10%; skips completed runs
python -m scripts.analyze --experiment replay
```

Output: `outputs/replay_comparison.png` (flip rate, AUROC, Recall@5%, budget for 80% recall).

## Number of incoming classes

```bash
python -m scripts.sweep_incoming --plan        # print the sampled CWE subsets only
python -m scripts.sweep_incoming               # default sizes 5 8 10 15 18, subset seed 42
python -m scripts.analyze --experiment incoming
```

Each candidate gets its own filtered data, pre-update scores and update under `outputs/incoming_<size>_subsetseed42_<n>/`. Outputs in `outputs/rq3_incoming_comparison/`: `changes.csv`, `ranking_metrics.csv`, `change_correlation.json` (Kendall τ-b of mean RCM vs flip rate), `incoming_comparison.png`.

## Status

The sweep results and figures are not yet committed to the repository. Commit the small CSV/JSON/PNG outputs (not checkpoints or data) under `results/` so the presentation numbers can be checked without retraining.
