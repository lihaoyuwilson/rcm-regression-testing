# RCM experiment plan

Primary system: CySecBERT CVE-to-CWE classification (old 25 CWEs; add 22).
Control task: CIFAR-100 ResNet-18 (90 old; add 10).

## Research questions

1. **Regression-test prioritization:** rank previously correct old test examples by pre-update RCM, softmax margin, incoming similarity, and random score. Measure AUROC, AP, Recall@budget, and budget needed to recover 80% of negative flips.
2. **Engineering applications:** predicted incoming-class culprit and CWE-taxonomy analysis; optionally change-level risk and risk-guided replay (separate experiments).
3. **Generalization:** repeat evaluation across incoming-class subsets, replay budgets, seeds, and image/text classification tasks.

## Leakage and reproducibility requirements

- Freeze the **old** encoder for all RCM embeddings, including incoming-class training examples.
- Compute centroids on train data only; reserve a disjoint test set.
- Produce pre-update scores *before* updating the model.
- Evaluate negative flips only where the old model was correct.
- Preserve train/test sample IDs, label mappings, seed, checkpoint hash, and config.
- Use identical update outcomes when comparing ranking baselines.
- Never tune RCM or baseline thresholds against the held-out update being evaluated.
- Treat all loss/accuracy figures as unmeasured until training has been run.

## First execution milestone

Prepare audited CVE single-label dataset, tokenize with CySecBERT tokenizer, train old classifier on the 25 most frequent CWEs, calculate RCM, fine-tune 25→47 with 5% replay, save aligned sample-level predictions and evaluation metrics.

This initial branch contains the tested **RCM mathematical core only**; it does not yet download data, fine-tune CySecBERT, or run any experimental claims.
