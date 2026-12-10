# RQ2: where do flips go, and can V0 tell?

Base run: 10,329 old-class tests V0 got right, 867 negative flips: 775 into incoming classes, 92 into other old classes. CWE 5.0 (2026-10-28), View 1000; 10,000 permutations.

## Flips into incoming classes (775)

| Measure | Observed | Uniform | Frequency-weighted | Permutation mean (95% null) | Enrichment | p |
|---|---|---|---|---|---|---|
| Destination related to the true CWE | **41.9%** | 5.7% | 6.0% | 9.8% (7.9%-11.9%) | 4.27x | 0.0001 |
| Predicted culprit related to the true CWE | **45.4%** | 5.7% | 6.0% | 8.8% (7.0%-10.7%) | 5.14x | 0.0001 |
| Predicted culprit = actual destination | **49.4%** | 4.5% | 5.3% | 7.9% (6.1%-9.8%) | 6.27x | 0.0001 |

Related = direct parent, child or sibling in the taxonomy. The predicted culprit is the incoming class whose centroid is closest to the test in V0's embedding space.

## Dominant destination per old class

| Classes | Matches | Uniform | Frequency-weighted | Permutation | Ratio to permutation | p |
|---|---|---|---|---|---|---|
| All old CWEs with incoming flips | **12/24 (50.0%)** | 5.1% | 6.5% | 6.9% | 7.20x | 0.0001 |
| Old CWEs with >=10 incoming flips | **9/17 (52.9%)** | 4.8% | 5.9% | 6.9% | 7.65x | 0.0001 |

Match: V0's most common predicted culprit for the class is among the most common actual incoming destinations of its flips.

## High-RCM triage (top 10% RCM, threshold -0.125)

| Category | Flips | Share | Mean RCM | Destination related | Culprit related | Culprit correct |
|---|---|---|---|---|---|---|
| High-RCM incoming flip | 510 | 58.8% | 0.004 | 54.5% | 59.0% | 54.5% |
| Lower-RCM incoming flip | 265 | 30.6% | -0.315 | 17.7% | 19.2% | 39.6% |
| Historical-class flip | 92 | 10.6% | -0.313 | 56.5% | 32.6% | n/a |

Flips into incoming classes have higher RCM than old-to-old flips: Mann-Whitney U = 47,919, p = 6.6e-08, rank-biserial = 0.34.

## Manual review (30 sampled flips, two reviewers)

| Category | Cases | Both reviewers say the culprit clue is supported | Agreement | Cohen's kappa |
|---|---|---|---|---|
| High-RCM incoming flip | 10 | 2 | 90.0% | 0.75 |
| Historical-class flip | 10 | 0 | 100.0% | n/a |
| Lower-RCM incoming flip | 10 | 0 | 70.0% | 0.00 |
| Overall | 30 | 2 | 86.7% | 0.46 |

Exploratory, text-only evidence: both reviewers supported the clue in 2 of 30 cases.

## Limitations

- Single observed update; no causal or cross-update inference
- Taxonomy agreement is structural, not manual semantic validation
- Dominant destination uses pre-update votes, not centroid-to-centroid similarity
- High-risk threshold is exploratory; permutation assumes exchangeability
- Ranking metrics (APFD, recall) are reported with RQ1

