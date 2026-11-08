# Experiments, reproduction and methodology

## One-page reproducibility contract

**Objective:** Rank held-out labeled old-class test examples using information available **before** an update. After updating the model, observe which originally correct tests changed from correct to incorrect (negative flips).

**Inputs:** Old checkpoint/tokenizer; old training rows; incoming training rows; old held-out test rows with labels and stable CVE IDs; exact old/incoming label mapping.

**Reference implementation:**

1. Train a 25-way CySecBERT classifier on old-class training data only, selecting the checkpoint with old-class validation data.
2. Freeze the old encoder. Extract final hidden-state **CLS vectors** for old training, incoming training and held-out old test rows.
3. Mean-pool the vectors separately for each class, using training examples only. For every old test x, compute maximum cosine similarity A to the 22 incoming centroids and cosine similarity B to the true old-class centroid.
4. Compute `RCM(x)=A(x)-B(x)` and record the incoming-class argmax. Larger RCM ranks first. The pilot assumes known old-test labels; predicting old labels rather than using ground-truth old labels is a different method.
5. Compute softmax margin uncertainty with the old model: `1-(p_top1-p_top2)`. Other comparison methods include incoming similarity A and random ranking.
6. Expand to 47 labels by copying 25 original head rows and randomly initializing 22 new rows, then fine-tune with all incoming training samples and 5% random replay of old training samples. **No risk score influences the training/replay set.**
7. Run the updated classifier on old held-out tests. A negative flip is `old_prediction == true_label && updated_prediction != true_label`.
8. Rank only initially correct old test cases. Measure AP, AUROC, Recall@5%/10% and test-count budget needed for 80% flip recall. Scores are pre-update, but retrospective ranking evaluation requires post-update test outcomes.

**Do not confuse** a 5% regression-testing budget with 5% training replay. Test budget counts originally correct old tests, assuming identical per-test execution costs; pre-scoring encoder inference cost is *not included* in reported test budget.

## Public command interface

| Command | Meaning | Key outputs |
| --- | --- | --- |
| `python -m scripts.prepare_data --stage download` | Download NVD 2022–2025 yearly feeds | `data/raw/cve.csv`, source metadata |
| `python -m scripts.prepare_data --stage prepare --input data/raw/cve.csv` | Stratified split and 25+22 mapping | `data/processed/cve_25_22/{train,val,test}.csv`, `manifest.json` |
| `python -m scripts.train --stage old` | Train original classifier | `outputs/old_cwe_seed42/best_model/` |
| `python -m scripts.evaluate --stage preupdate` | Freeze encoder; calculate RCM and baselines | `outputs/preupdate_seed42/preupdate_scores.csv` |
| `python -m scripts.train --stage update` | Incremental fine-tune with replay | `outputs/update_seed42/old_test_regressions.csv` |
| `python -m scripts.evaluate --stage ranking` | Evaluate negative-flip prioritization | `outputs/rq1_seed42/ranking_metrics.json` |
| `python -m scripts.analyze --experiment budget` | Budget curves, per-class regressions | `outputs/diagnostics_seed42/` |
| `python -m scripts.analyze --experiment ablation` | Remove selected CWE groups, paired bootstrap | `outputs/experiment2_seed42/` |
| `python -m scripts.analyze --experiment diagnosis` | Top-3 incoming destinations, class association | `outputs/experiment3_seed42/` |
| `python -m scripts.analyze --experiment mechanism` | RCM decomposition and flip types | `outputs/experiment4_seed42/` |

Each stage accepts its original underlying script flags. Full runs train two classifiers and embed many examples. For a smoke test:

```bash
python -m scripts.train --stage old --max-train-samples 200 --max-val-samples 100 --max-steps 10 --output-dir outputs/old_smoke
python -m scripts.train --stage update --max-new-samples 200 --max-replay-samples 100 --max-steps 10 --output-dir outputs/update_smoke
```

The smoke test is for checking wiring, **not scientific accuracy**. The update smoke example assumes you have prepared data, original checkpoint and full pre-update score CSV in their default paths.

## Research results and interpretation

One seed-42 CVE update: 10,321 originally correct old tests; 818 regressions; 743 flip to newly added labels, 75 to different old labels. RCM discovers 396/818 at 5% test budget versus softmax 302/818. At 10%, RCM discovers 536/818 versus softmax 499/818. Original model old-test accuracy 91.03%; updated model old-test accuracy 84.22%.

Ablating CWE-770 and CWE-787 from evaluation leaves RCM Recall@5% 55.57% vs softmax 45.95%; at 10%, RCM 69.76% vs softmax 73.65%. These post-hoc population exclusions do not establish causal influence.

On 743 incoming-destination flips, nearest incoming centroid matches the updated prediction 375 times at Top-1 and 572 at Top-3. This **is not proof of root cause**.

Mechanism exploration: comparing each regression type against unchanged old examples, incoming similarity is weak for old→old errors while old-model softmax uncertainty is strong. All reported findings need independent updates/seeds for generalization.

## Suggested independent comparisons

1. **Code-level replication:** same input files, trained checkpoint, update procedure, and metrics; compare sample-level scores and predictions by CVE ID.
2. **Change of update method:** train a fresh 47-way classifier on all old+new training samples, keeping old-test cohort, label mapping and test split fixed; report training budget and data volume. This probes an entirely different update condition. Do not call this a code-level replication.
3. **Replication across seeds:** hold prepared dataset, old model and pre-update scores fixed, rerun update with independent seeds; report results across runs.
4. **Transfer beyond CVE:** use a different dataset/model with appropriately defined representation and centroids.

## Known limitations

Random stratified CVE splits do not emulate chronological deployment, and related CVE descriptions can leak information across splits. NVD feeds evolve, so pinning the exact source and class manifest is important. Validation used for selecting checkpoints must be kept distinct from held-out evaluation outcomes. Metrics from a single model update do not support broad causal/generalization claims. No improved RCM weighting should be selected on the same outcomes on which performance is reported.
