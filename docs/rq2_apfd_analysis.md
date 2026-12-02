# Independent seed-42 APFD and RQ2 analysis

Contribution: Md Ariful Hossain — SOEN 6221. Analysis of the default CVE-to-CWE update (25 → 47 classes, 5% replay). This supplements the team's existing experiments, rather than replacing them.

## Reproduce without a GPU

The script is `scripts/analyze_rq2_apfd.py` and its tests are in `tests/test_analyze_rq2_apfd.py`. Python dependencies (numpy, pandas, scipy, matplotlib, pytest) are covered by `requirements.txt`, which includes `requirements-analysis.txt`.

Extract the original `RCM_Research_Contribution_Final.zip` into a directory outside the repository (example: `../RCM_Research_Contribution_Final`). Use the exact exported data and CWE XML, not a fresh download. From the repository root:

```bash
python -m scripts.analyze_rq2_apfd \
  --regressions ../RCM_Research_Contribution_Final/outputs/update_seed42/old_test_regressions.csv \
  --preupdate ../RCM_Research_Contribution_Final/outputs/preupdate_seed42/preupdate_scores.csv \
  --data-dir ../RCM_Research_Contribution_Final/processed/cve_25_22 \
  --cwe-xml ../RCM_Research_Contribution_Final/outputs/ariful_analysis/cwe_catalog.xml \
  --output-dir ../RCM_Research_Contribution_Final/recomputed
python -m pytest -q
```

The standalone script requires neither torch nor the model weights to run. Do not overwrite the original export. Do not run Python with `-O` (input checks use assertions). It reproduces ten analysis CSVs and two figures, and generates analysis metadata. Random ranking uses seeds 0–999; permutation uses NumPy's default RNG, seed 42, 10,000 trials. Results are deterministic for these saved inputs and compatible library versions.

## Cohort and training

CySecBERT, seed 42, three epochs per model, batch size 8, gradient accumulation 2, max length 256, learning rate 2e-5. The prepared dataset contains 61,400 training, 13,156 validation and 13,159 test records, with 52,949 old-class training records and 8,451 incoming records. The update used 2,647 old training records (4.99915% replay). Full V0 training was 9,930 optimization steps; the smoke warning in the original workflow is unconditional. V0 test accuracy 90.445%, updated old-class accuracy 83.993%, updated incoming-class accuracy 79.824% (last metric from the saved summary, not independently regenerated because incoming predictions are not included). 10,261 of 11,345 old-class test cases were previously correct; 802 regressed (7.816% of eligible cases), including 710 incoming-class and 92 historical-class errors.

## Analysis definitions

- RQ1: rank only V0-correct old test cases by descending RCM, softmax margin risk or incoming similarity. Tie-break by ascending CVE ID. Random rankings are averaged over 1,000 permutations. APFD treats each negative flip as one detection target; it is equivalent to the trapezoidal discovery area for this convention, **not distinct software-fault-level APFD**. Budget prefixes use ceil(n × fraction).
- RQ2 taxonomy: CWE 5.0 (2026-10-28), View 1000, SHA-256 `47165a9593def89c69b9ef50c34d99ac68db55df8373613e85e9cc9ceecefb1d`. Only direct parent, direct child or siblings sharing an immediate parent count as related. Parent/child take precedence over sibling; 984 weaknesses, 1,106 edges, all 47 study CWEs present. The headline taxonomy and culprit comparisons are conditional on 710 incoming-destination flips. All 802 are retained in the detailed taxonomy table.
- Chance: uniform among 22 incoming classes; weighted by incoming-class training counts; and permutation nulls preserving empirical destination marginals. For actual taxonomy, shuffle actual destinations relative to original classes. For predicted taxonomy and Top-1, shuffle predicted culprits relative to fixed original classes/actual destinations. One-sided Monte Carlo p = (1 + number of null values at least observed)/(10,000 + 1). Null percentiles are not confidence intervals for observed rates.
- Dominant destination: per old CWE, take the modal predicted culprit over all V0-correct tests, compare with the modal actual incoming destination among incoming flips. Count a match if the modal sets intersect. Report all 25 classes and the descriptive subset with at least 10 flips. This is a voting proxy, not the proposal's exact centroid-to-centroid comparison.
- Triage: high RCM defined exploratorily as at or above the 90th percentile of the eligible cohort (−0.1901417284). Incoming flips split by this threshold; historical flips grouped separately. The Mann–Whitney U comparison uses all incoming vs historical flips, two-sided; rank-biserial effect size 2U/(n1*n2)−1. Historical culprit accuracy is undefined for the incoming-only predictor.

## Results

| Ranking | APFD | Recall@5% | Recall@10% | Tests for 80% |
|---|---:|---:|---:|---:|
| RCM | 82.15% | 46.01% | 63.09% | 2,551 |
| Softmax | 87.84% | 37.91% | 60.35% | 1,863 |
| A-only | 72.92% | 28.80% | 38.40% | 6,097 |
| Random | 49.99% | 5.05% | 10.03% | 8,205.376 (mean) |

RCM detects 369 vs 304 flips at the 5% budget (514 tests), but Softmax wins on overall discovery area and 80% detection effort. RCM is advantageous at the measured small budgets (1%, 5%, 10%), not universally.

| RQ2 metric (710 incoming flips) | Observed | Uniform | Training-weighted | Permutation | Enrichment vs permutation |
|---|---:|---:|---:|---:|---:|
| True CWE vs actual destination related | 32.82% (233) | 5.34% | 5.00% | 9.94% | 3.30× |
| True CWE vs predicted culprit related | 32.54% (231) | 5.34% | 5.00% | 8.84% | 3.68× |
| Exact culprit Top-1 match | 46.90% (333) | 4.55% | 4.82% | 6.60% | 7.11× |

All three permutation comparisons yielded zero exceedances in 10,000 trials (corrected empirical p = 1/10001 ≈ 0.0001). These comparisons are conditional on the observed update and the null exchangeability assumption. Across all 802 flips, 240 predicted culprit pairs are related (29.93%); the headline chance comparisons above apply only to the incoming subset.

Dominant destination voting: 10/25 classes (40%); 8/17 classes with ≥10 incoming flips (47.06%). Ties counted by modal-set intersection. Class-level chance baselines are reported in [rq2_followup_class_chance.md](rq2_followup_class_chance.md); the manual 30-case review is in [rq2_followup_diagnostic_review.md](rq2_followup_diagnostic_review.md).

| Triage | n | Share of all flips | Actual taxonomy rate | Predicted taxonomy rate | Top-1 |
|---|---:|---:|---:|---:|---:|
| High-RCM incoming | 485 | 60.47% | 37.53% | 38.14% | 50.52% |
| Lower-RCM incoming | 225 | 28.05% | 22.67% | 20.44% | 39.11% |
| Historical | 92 | 11.47% | 59.78% | 9.78% | N/A |

Incoming flips have higher RCM than historical flips (U=50,453, p=1.7343e−17, rank-biserial=0.5448). This suggests prioritizing inspection of potentially overlapping classes versus training-related issues, but does not identify causal mechanisms.

## Verification and limitations

- All ten exported analysis CSVs were reproduced numerically (rtol=1e-9, atol=1e-12), including all random and permutation trials. APFD was separately checked against the trapezoidal cumulative discovery curve. Model predictions were not regenerated; the analysis uses exported predictions. The team repository's 39 tests and four added APFD tests passed together (43 passed).
- All three splits have unique CVE IDs and no cross-split CVE-ID intersection. Exact descriptions nonetheless recur across splits: 695 test rows (472 distinct descriptions) match a training description. This is a potential leakage / dependence concern; no deduplicated or temporal rerun was performed. Report this limitation, rather than treating the split as leakage-free.
- One seed and one update; no generalization to additional seeds, updates or tasks is claimed. NVD snapshot may differ from other team runs. The permutation and rank tests are descriptive/conditional and may overstate evidence if samples are dependent; multiple comparisons were not adjusted.
- Manual review of approximately 30 CVEs per category, independent adjudication, exact centroid-to-centroid comparison, incoming Top-3 on this run, and causal interventions remain open. This export contains only Top-1 culprit predictions, not the full centroid matrix.
- No new GPU training is needed to reproduce the analysis. Preserve original ZIP and notebook separately. Do not commit raw CVE datasets, model checkpoints, the full taxonomy or per-CVE files unless the team requests it.
