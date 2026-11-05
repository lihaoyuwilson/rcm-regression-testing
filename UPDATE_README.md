# Stage 2: fixed 25→47 CWE model update

**Prerequisites:** Successfully run `scripts.train_old_cwe` and
`scripts.score_preupdate`; retain their checkpoints and CSV results.

The update keeps all 8,446 incoming training examples and takes a deterministic,
uniformly random 5% replay subset from 52,909 old training samples (~2,645).
It does **not** use RCM to choose replay examples: the treatment being evaluated
is the predictor, not an improved update algorithm.

## Update smoke test (10 optimizer steps only)

```bash
python -m scripts.update_cwe \
  --max-new-samples 200 --max-replay-samples 100 \
  --max-steps 10 --output-dir outputs/update_smoke
```

This verifies the 47-class model can initialize, train, validate, and export
aligned old/new test predictions. It is **not** a reportable experiment.

## Full default update

```bash
caffeinate -i python -m scripts.update_cwe \
  --output-dir outputs/update_seed42 \
  --seed 42 --epochs 3 --batch-size 8 --grad-accum 2 --max-length 256
```

Upon success inspect:

```bash
cat outputs/update_seed42/summary.json
cat outputs/update_seed42/validation_metrics.json
```

The script writes `old_test_regressions.csv` alongside pre-update RCM scores,
old and updated predictions, true class, predicted threatening class and the
negative-flip indicator. It also writes the updated model checkpoint and
per-class recall, and calculates *both* unconditional and originally-correct
negative-flip rates. Old and incoming test accuracy are reported separately.

**Important:** This is an initial implementation; run the smoke test and inspect
training behavior before using it for full research. Results are not available
until a local experiment is run. The script has not been validated on your Mac
yet.
