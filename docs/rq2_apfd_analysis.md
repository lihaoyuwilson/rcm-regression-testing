# RQ2 analysis: method

Contribution: Md Ariful Hossain. RQ2 asks where negative flips go after the default CVE-to-CWE update (25 → 47 classes, 5% replay, seed 42) and whether the frozen V0 can tell beforehand. The analysis is the `rq2` stage of the pipeline (`rcm/pipeline/rq2.py`):

```bash
python -m rcm.pipeline rq2
```

It needs no GPU or model weights, only the base run (`outputs/update_seed42`, `outputs/preupdate_seed42`), the prepared data and the CWE catalog XML at `data/raw/cwec.xml`. Do not run Python with `-O` (input checks use assertions). Outputs go to `results/pipeline/rq2/`; the summary is [results/pipeline/rq2/README.md](../results/pipeline/rq2/README.md). APFD and recall at budget for every method are reported by the `rq1` stage (`results/pipeline/rq1/`) with the definitions below.

## Definitions

- Ranking (reported with RQ1): rank only V0-correct old test cases by descending risk score. Tie-break by ascending CVE ID. Random rankings are averaged over 1,000 permutations. APFD treats each negative flip as one detection target; it equals the trapezoidal discovery area for this convention, **not software-fault-level APFD**. Budget prefixes use ceil(n × fraction).
- Taxonomy: CWE 5.0 (2026-10-28), View 1000. Only a direct parent, direct child or sibling sharing an immediate parent counts as related; parent/child take precedence over sibling. The headline taxonomy and culprit comparisons are conditional on flips into incoming classes; all flips are kept in the detailed taxonomy table.
- Predicted culprit: the incoming class whose training centroid is closest to the test in V0's embedding space.
- Chance: uniform among the 22 incoming classes; weighted by incoming-class training counts; and permutation nulls that keep the empirical destination marginals. For actual taxonomy, shuffle actual destinations relative to original classes. For predicted taxonomy and Top-1, shuffle predicted culprits relative to fixed original classes/actual destinations. One-sided Monte Carlo p = (1 + number of null values at least the observed)/(10,000 + 1). Null percentiles are not confidence intervals for observed rates.
- Dominant destination: per old CWE, take the modal predicted culprit over all V0-correct tests and compare it with the modal actual incoming destination among its incoming flips. A match means the modal sets intersect. Reported for all old classes with incoming flips and for the subset with at least 10. This is a voting proxy, not a centroid-to-centroid comparison. Details in [rq2_followup_class_chance.md](rq2_followup_class_chance.md).
- Triage: high RCM is, exploratorily, at or above the 90th percentile of the eligible cohort. Incoming flips are split by this threshold; historical (old-to-old) flips are grouped separately. The Mann–Whitney U test compares all incoming vs historical flips, two-sided; rank-biserial effect size 2U/(n1·n2) − 1. Culprit accuracy is undefined for historical flips.
- Manual review: [rq2_followup_diagnostic_review.md](rq2_followup_diagnostic_review.md).

## Limitations

- One seed and one update; no generalization to other updates or tasks is claimed. The permutation and rank tests are descriptive and conditional, and may overstate evidence if samples are dependent; multiple comparisons are not adjusted.
- Splits have unique CVE IDs, but some exact descriptions recur across splits. This is a potential dependence concern; no deduplicated or temporal rerun was performed.
