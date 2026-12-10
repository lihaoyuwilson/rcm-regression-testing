## Robustness: method differences across all runs

Paired differences on each of the 14 runs (seeds 0/21/42 and every seed-42 condition); wins = runs where the first method is better.

| Comparison | Runs | Recall@5% diff (mean) | wins | APFD diff (mean) | wins | AUROC diff (mean) | wins |
|---|---|---|---|---|---|---|---|
| Hybrid: RCM + Softmax minus Softmax margin | 14 | +4.9% | 13 | +0.004 | 12 | +0.005 | 12 |
| Hybrid: RCM + Softmax minus RCM | 14 | +4.5% | 7 | +0.092 | 14 | +0.098 | 14 |
| RCM minus Softmax margin | 14 | +0.4% | 9 | -0.087 | 0 | -0.093 | 0 |
| Hybrid: Extended RCM + Softmax minus Hybrid: RCM + Softmax | 14 | +0.1% | 6 | +0.000 | 12 | +0.000 | 12 |
| Extended RCM minus RCM | 14 | +2.1% | 7 | +0.048 | 14 | +0.050 | 14 |
