# RQ2: 30-case diagnostic review

## Method and provenance
The two reviewers' ratings are in `data/manual_review/rq2_review_results.csv`; the cases were sampled from an earlier seed-42 run of the same update.

Ten cases per category were randomly selected from the previous balanced 90-case sample (parent seed 3407, subset seed 20261129). Candidate A/B order was randomized in the original review preparation. The second workbook omitted AI suggestions, RCM scores, group labels and the answer key. Each candidate was rated Y (specific supporting clue), N (no specific supporting clue or conflicting mechanism), or U (insufficient/ambiguous evidence). The predicted candidate is the pre-update incoming culprit, including for historical flips; not necessarily the actual destination.

Both submitted workbooks contain 30 rows marked Reviewed. Reviewer 1 used the AI-assisted draft; ratings and evidence remain unchanged from that draft. Reviewer 2 submitted the blinded form. Actual review conduct, identity and independence cannot be independently verified from the files. Do not describe this as two independent unaided human reviews. Disagreements were retained without adjudication.

## Results
| Category | n | Both support culprit | Both do not support | Both unclear | Disagree | Agreement |
|---|---:|---:|---:|---:|---:|---:|
| High-RCM incoming | 10 | 2 | 7 | 0 | 1 | 90% |
| Lower-RCM incoming | 10 | 0 | 7 | 0 | 3 | 70% |
| Historical | 10 | 0 | 10 | 0 | 0 | 100% |
| Overall | 30 | 2 | 24 | 0 | 4 | 86.67% |

Predicted-culprit agreement: 26/30, Cohen's kappa 0.464286. Across both candidates per case: 49/60, kappa 0.718910. Neither submitted review rated both candidates supported for any of the 30 cases. Historical-group culprit kappa is undefined because both reviewers assigned N throughout.

## Interpretation and limitations
Only two cases had mutually supported predicted-culprit clues. This is exploratory, text-only evidence from one update with small stratified samples; it does not demonstrate semantic overlap, causation, or generalization. N means the description did not support a specific clue, not proof of absence of the weakness. Agreement is not accuracy. The overall rate is for the balanced sample, not an estimate weighted to all regressions. AI anchoring and unverified reviewer independence limit interpretation.

## Recompute
From the repository root (requires pandas and numpy):

```bash
python -m rcm.pipeline rq2   # writes results/pipeline/rq2/review_summary.csv
```
