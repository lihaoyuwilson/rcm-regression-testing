# RQ2 follow-up: class-level dominant-destination chance baseline

## Input and matching rule

The source is the saved independent seed-42 25-to-47 CWE update (5% old-data replay), exported in `RCM_Research_Contribution_Final.zip`. There are 10,261 old-model-correct test cases and 710 negative flips into the 22 incoming classes. For each old CWE, the pre-update prediction is the modal predicted incoming culprit over **all** eligible old samples in that class, not just samples that subsequently flip. Ground truth is the set of incoming destinations tied for the largest number of negative flips in that old class. A match means the predicted mode belongs to the ground-truth modal set. All 25 predicted modes are unique; three actual modal sets are tied. The script recomputes all class-level rows and asserts agreement with the previously exported `rq2_dominant_destinations.csv`.

## Chance baselines

For each evaluated class, let S be its observed set of tied dominant destinations. Each baseline predicts one incoming class. Uniform chance gives |S|/22; training-frequency chance sums the incoming training frequencies over S. For the frequency-preserving permutation baseline, predicted modal labels are shuffled among the evaluated old CWEs (uniformly over permutations), retaining the frequency of each predicted modal label. This randomizes correspondence while holding the actual modal sets fixed. Its exact expected rate is the average across classes of the fraction of shuffled labels belonging to S. The subset of 17 classes with at least 10 incoming flips is evaluated separately with its own predicted-mode distribution. Classes are weighted equally, not by CVE count. Using 10,000 seeded permutation trials per group (seed 3407; one random generator used sequentially), the empirical one-sided p-value is (1 + count(null matches >= observed matches))/(10,000 + 1). Null intervals are empirical 2.5th and 97.5th percentiles, not confidence intervals for the observed agreement.

## Results

| Group | Observed | Uniform expected | Training-frequency expected | Frequency-preserving permutation expected | Empirical p |
|---|---:|---:|---:|---:|---:|
| All 25 old CWEs | 10/25 (40.00%) | 5.27% | 6.09% | 4.96% | 1/10001 |
| 17 CWEs with >=10 incoming flips | 8/17 (47.06%) | 5.08% | 5.65% | 4.84% | 1/10001 |

No simulated trial reached the observed count in either group. The exact expected permutation counts are 1.24 and 0.8235, respectively; observed-to-null enrichment is 8.06x and 9.71x. With actual ties removed as a descriptive sensitivity check, agreement is 8/22 and 7/15. The Monte Carlo mean differs slightly from the analytical expectation due to finite sampling. The findings support above-chance class-level diagnostic association under these specific nulls. They do not demonstrate causal effects or generalization to other updates, and the >=10-flip subset is defined using observed post-update outcomes. The two groups overlap; the p-values are descriptive tests under a conditional exchangeability assumption, not independent confirmatory tests. Uniform and training-frequency guessing are single-label baselines rather than simulated sample-level voting algorithms. The result uses culprit voting, not a direct comparison of old and incoming centroids.

## Reproduction

Run from the repository root with numpy and pandas installed:

```bash
python scripts/analyze_class_dominant_chance.py --archive /path/to/RCM_Research_Contribution_Final.zip --output-dir /tmp/rq2_class_chance
```

The archive is the separately shared experimental export, not a model checkpoint. No model training or GPU is needed. The command produces summary, per-class detail, and raw permutation trials CSVs. The prior run archive must include the original exported dominant-destination table for the cross-check. The committed summary and details are sufficient to interpret the analysis. The independent human review is a separate follow-up and is not reported as complete in these results.
