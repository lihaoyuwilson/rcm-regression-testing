# Stage 1: Fine-tune the original CWE classifier

Use the prepared NVD CSV and manifest in `data/processed/cve_25_22/`.
The checkpoint is the official [CySecBERT](https://huggingface.co/markusbayer/CySecBERT) (`markusbayer/CySecBERT`), an English cybersecurity-domain BERT-base model.

## Install

```bash
python -m pip install -r requirements-train.txt
python -m pytest -q
```

## Short smoke test first (Mac MPS supported)

```bash
python -m scripts.train_old_cwe --max-train-samples 200 --max-val-samples 100 --max-steps 10 --output-dir outputs/old_smoke
```

This intentionally trains only briefly; the results are **not** suitable for answering research questions. Confirm checkpoint loading, loss logging, an evaluation pass, and `outputs/old_smoke/best_model/`.

## Full initial 25-CWE experiment

```bash
python -m scripts.train_old_cwe --output-dir outputs/old_cwe_seed42 --seed 42 --epochs 3 --batch-size 8 --grad-accum 2 --max-length 256
```

An epoch can take substantial time locally. Check disk space and keep your Mac awake. The runner saves Hugging Face checkpoints after each epoch, a final best-model directory, run configuration and validation metrics. It uses old-class training and validation rows only. The held-out test set is not used at this stage.

## Next stage (not yet implemented)

Compute old-test embeddings and incoming-class centroids with the **frozen original encoder**, then fine-tune the 25→47 class incremental update with 5% old-data replay and evaluate actual negative flips. The first-stage trainer does not yet perform these operations.
