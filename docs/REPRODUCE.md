# Reproduction guide: the minimal RCM experiment

## Core question

Can risk scores computed **before** a model update prioritize old-class test cases that will become incorrect **after** the update?

## Independent implementation contract

**Inputs:** old model and tokenizer; labeled old training examples; labeled incoming-class training examples; labeled held-out old test examples; fixed old/incoming label mapping. For deployment where labels are not available for candidate tests, the own-class centroid would need a prediction-based alternative; this pilot uses known test labels.

1. Encode each old/incoming **training** example using the frozen original encoder; take the final hidden-state CLS vector (the current reference implementation).
2. Average vectors per label to form old and incoming centroids. Do not use test examples in centroids.
3. Encode old test examples using the same old encoder; compute cosine similarity to their own original centroid (B) and maximum cosine to an incoming centroid (A).
4. Calculate `RCM = A - B`; sort **descending**. Record the incoming centroid with the largest cosine as the predicted incoming destination.
5. Record the old model's top-two probability margin on each old test example; `softmax_margin_risk = 1 - (p1 - p2)`. All methods rank the **same** old-model-correct evaluation cohort.
6. Independently update the classifier (25→47 in the pilot) without using RCM or test outcomes to choose its training/replay data.
7. **After** updating, infer on the held-out old test set. Define a negative flip only when the old classifier was correct and the updated classifier is incorrect.
8. Evaluate rank-based outcomes (AP, AUROC and recall at fixed *test-count* budgets such as 5%, 10%). A 5% budget means approximately 5% of originally correct old-class tests executed after updating; it does not count pre-update scoring inference cost.

For reproducing **the same result**, use the same source snapshots/splits, checkpoint, tokenizer, hyperparameters, replay IDs and random seeds. An independent implementation using different architectures/training produces a new experimental condition, not necessarily a code-level replication.

## Exact pipeline invocation

See the root [README](../README.md) for the six core commands. They use default paths under:

```text
data/raw/cve.csv
data/processed/cve_25_22/
  train.csv
  val.csv
  test.csv
  manifest.json
outputs/old_cwe_seed42/best_model/
outputs/preupdate_seed42/preupdate_scores.csv
outputs/update_seed42/old_test_regressions.csv
outputs/rq1_seed42/ranking_metrics.json
```

Do not include `data/` or `outputs/` in a source-code archive by default: they may be large. If sharing experimental results separately, provide **the dataset manifest, training/update configuration, environment package versions, evaluation CSV and metric JSON** (plus checkpoint or reproducible reference if permitted). Do not claim an exact, byte-identical replication based on seed alone.

## Computational requirements and limitations

- Original training / updating: transformer fine-tuning, GPU preferred.
- Pre-update scoring: frozen-model inference for old training, incoming training and old test rows.
- Ranking evaluation, class ablation, mechanism analysis: CPU only, using saved CSVs.
- Experiment 3 Top-3 diagnosis: additional frozen-model inference, not retraining.
- Reports from different populations must state eligible-test count, flip count, and budget denominator.
- Do not fit/tune hybrid scores to the held-out seed-42 flip labels and report that same update as an independent test.
- The random stratified split is not a realistic chronology. CVE descriptions may have duplicates or near-duplicates; NVD feeds change. These limitations remain open.

## Test protocol for a teammate

1. Run `python -m pytest -q`.
2. Check the manifest against the pilot: 25 old CWEs and 22 incoming CWEs.
3. Run a small model smoke test (refer to `TRAINING_README.md` and `UPDATE_README.md`); smoke metrics are **not** research results.
4. Run the complete pipeline and ensure that the pre-update score CSV and post-update outcome CSV align on `cve_id` and labels.
5. Report original accuracy, updated old/new accuracy, eligible test count, negative flips, and RCM vs softmax AP/AUROC/Recall@5%/10%.
6. Keep other model-update strategies (retraining from scratch, changed replay fraction, different incoming classes) in separate experiment directories.

## Naming of experimental conditions

- **Incremental fine-tuning:** initialize 47-class head with copied 25 old classifier rows and 22 newly initialized rows; fine-tune on all incoming training data and 5% random replay of old train rows.
- **Full retraining:** a *new comparison to implement*; define initialization and all-class training budget explicitly. Training from scratch on the union of old+new data is not the same as continuing fine-tuning. To compare fairly, measure both accuracy and negative flips on a shared old-test cohort; choose an agreed compute/data budget and report any differences.

