# RQ2 follow-up: class-level dominant-destination chance baseline

## Input and matching rule

The input is the pipeline's seed-42 base run (25 → 47 CWE update, 5% old-data replay): old-class tests V0 got right and their negative flips into the 22 incoming classes. For each old CWE, the pre-update prediction is the modal predicted incoming culprit over **all** eligible old samples in that class, not just samples that later flip. Ground truth is the set of incoming destinations tied for the most negative flips in that old class. A match means the predicted mode belongs to that modal set.

## Chance baselines

For each evaluated class, let S be its observed set of tied dominant destinations. Each baseline predicts one incoming class. Uniform chance gives |S|/22; training-frequency chance sums the incoming training frequencies over S. For the frequency-preserving permutation baseline, predicted modal labels are shuffled among the evaluated old CWEs (uniformly over permutations), retaining the frequency of each predicted modal label. This randomizes correspondence while holding the actual modal sets fixed. Its exact expected rate is the average across classes of the fraction of shuffled labels belonging to S. The subset of classes with at least 10 incoming flips is evaluated separately with its own predicted-mode distribution. Classes are weighted equally, not by CVE count. Using 10,000 seeded permutation trials per group (seed 3407; one random generator used sequentially), the empirical one-sided p-value is (1 + count(null matches >= observed matches))/(10,000 + 1). Null intervals are empirical 2.5th and 97.5th percentiles, not confidence intervals for the observed agreement.

## Results

See the "Dominant destination per old class" table in [results/pipeline/rq2/README.md](../results/pipeline/rq2/README.md); per-class rows are in `rq2_class_chance_details.csv` and the summary in `rq2_class_chance_summary.csv`. The subset with at least 10 incoming flips is defined from observed post-update outcomes, and the two groups overlap, so the p-values are descriptive tests under a conditional exchangeability assumption, not independent confirmatory tests. The result uses culprit voting, not a direct comparison of old and incoming centroids.

## Reproduction

Part of the `rq2` stage (`python -m rcm.pipeline rq2`), which writes the summary, per-class detail and raw permutation trials to `results/pipeline/rq2/`. No model training or GPU is needed.
