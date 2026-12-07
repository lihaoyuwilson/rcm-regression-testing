"""Pre-update embedding extraction and RCM scoring for CVE-to-CWE.

This script NEVER fine-tunes a model. It freezes the saved old classifier and
uses ONLY training rows to estimate class centroids. The old held-out test rows
are used solely for pre-update predictions and RCM risk scores.

Run: python -m rcm.workflows.score_preupdate
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from rcm.scoring import score_rcm


def read_rows(path: Path, phase: str) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"cve_id", "description", "label", "phase"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing CSV fields in {path}: {required}")
        return [{**r, "label": int(r["label"])} for r in reader if r["phase"] == phase]


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, class_ids: range) -> float:
    scores = []
    for c in class_ids:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        scores.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return float(np.mean(scores))


def extract(model, tokenizer, rows: list[dict], device, batch_size: int, max_length: int):
    """Return pre-classifier CLS embeddings, old-class predictions, and margin risk."""
    import torch
    from transformers import DataCollatorWithPadding

    if not rows:
        raise ValueError("Cannot embed an empty subset")
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    embeddings = []
    predictions = []
    margins = []
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            batch_rows = rows[offset : offset + batch_size]
            features = tokenizer(
                [r["description"] for r in batch_rows],
                truncation=True, max_length=max_length, padding=False,
            )
            items = [{key: value[i] for key, value in features.items()} for i in range(len(batch_rows))]
            encoded = {k: v.to(device) for k, v in collator(items).items()}
            output = model(**encoded, output_hidden_states=True, return_dict=True)
            cls = output.hidden_states[-1][:, 0, :].float()
            probs = torch.softmax(output.logits.float(), dim=-1)
            top2 = torch.topk(probs, k=2, dim=1).values
            embeddings.append(cls.cpu().numpy())
            predictions.append(output.logits.argmax(dim=1).cpu().numpy())
            margins.append((1.0 - (top2[:, 0] - top2[:, 1])).cpu().numpy())
            if (offset // batch_size) % 100 == 0:
                print(f"Embedded {min(offset + batch_size, len(rows))}/{len(rows)}", flush=True)
    return np.concatenate(embeddings), np.concatenate(predictions), np.concatenate(margins)


def class_centroids(embeddings: np.ndarray, labels: np.ndarray, class_ids: list[int]):
    centroids = []
    counts = {}
    for c in class_ids:
        mask = labels == c
        count = int(mask.sum())
        if count == 0:
            raise ValueError(f"No training examples for class {c}")
        counts[str(c)] = count
        centroids.append(embeddings[mask].mean(axis=0))
    return np.stack(centroids), counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/cve_25_22"))
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/old_cwe_seed42/best_model"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/preupdate_seed42"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()
    if args.batch_size < 2 or args.max_length < 8:
        raise ValueError("Batch size >=2 and max length >=8 required")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    metadata = json.loads((args.data_dir / "manifest.json").read_text())
    old_count = int(metadata["old_class_count"])
    new_count = int(metadata["incoming_class_count"])
    train_old = read_rows(args.data_dir / "train.csv", "old")
    train_new = read_rows(args.data_dir / "train.csv", "new")
    test_old = read_rows(args.data_dir / "test.csv", "old")
    if not train_old or not train_new or not test_old:
        raise ValueError("Expected nonempty old/new training and old test subsets")

    device = torch.device("mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device {device}; old train {len(train_old)}; new train {len(train_new)}; old test {len(test_old)}", flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if model.config.num_labels != old_count:
        raise ValueError(f"Checkpoint has {model.config.num_labels} classes; expected {old_count}")
    for param in model.parameters():
        param.requires_grad_(False)

    print("Computing OLD-class centroids from TRAINING data only", flush=True)
    z_old, _, _ = extract(model, tokenizer, train_old, device, args.batch_size, args.max_length)
    old_c, old_counts = class_centroids(z_old, np.array([r["label"] for r in train_old]), list(range(old_count)))
    del z_old

    print("Computing INCOMING-class centroids through FROZEN old encoder", flush=True)
    z_new, _, _ = extract(model, tokenizer, train_new, device, args.batch_size, args.max_length)
    new_c, new_counts = class_centroids(z_new, np.array([r["label"] for r in train_new]),
                                        list(range(old_count, old_count + new_count)))
    del z_new

    print("Scoring held-out OLD-class test examples (no model update yet)", flush=True)
    z_test, old_predictions, softmax_risk = extract(model, tokenizer, test_old, device, args.batch_size, args.max_length)
    y = np.array([r["label"] for r in test_old])
    scores = score_rcm(z_test, y, old_c, np.arange(old_count), new_c,
                       np.arange(old_count, old_count + new_count))
    # C for Extended RCM: similarity to the closest other old-class centroid.
    from rcm.workflows.score_old_margin import old_margin_components
    _, closest_old_sim, closest_old = old_margin_components(z_test, y, old_c)
    old_correct = old_predictions == y
    accuracy = float(old_correct.mean())
    f1 = macro_f1(y, old_predictions, range(old_count))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.output_dir / "preupdate_scores.csv"
    fields = ["cve_id", "true_label", "old_prediction", "old_correct", "rcm",
              "incoming_similarity", "own_similarity", "softmax_margin_risk", "predicted_culprit",
              "closest_old_similarity", "closest_old_label", "old_margin"]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, sample in enumerate(test_old):
            writer.writerow({
                "cve_id": sample["cve_id"], "true_label": int(y[i]),
                "old_prediction": int(old_predictions[i]), "old_correct": int(old_correct[i]),
                "rcm": float(scores["rcm"][i]),
                "incoming_similarity": float(scores["incoming_similarity"][i]),
                "own_similarity": float(scores["own_similarity"][i]),
                "softmax_margin_risk": float(softmax_risk[i]),
                "predicted_culprit": int(scores["predicted_culprit"][i]),
                "closest_old_similarity": float(closest_old_sim[i]),
                "closest_old_label": int(closest_old[i]),
                "old_margin": float(closest_old_sim[i] - scores["own_similarity"][i]),
            })
    summary = {
        "model_dir": str(args.model_dir), "data_dir": str(args.data_dir),
        "old_class_count": old_count, "incoming_class_count": new_count,
        "old_train_size": len(train_old), "incoming_train_size": len(train_new),
        "old_test_size": len(test_old), "old_test_accuracy": accuracy,
        "old_test_macro_f1": f1, "eligible_previously_correct_test_examples": int(old_correct.sum()),
        "old_train_class_counts": old_counts, "new_train_class_counts": new_counts,
        "embedding_definition": "last_hidden_state[:,0,:] of frozen old CySecBERT",
        "ground_truth_negative_flips_available": False,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Old test accuracy: {accuracy:.4f}; macro F1: {f1:.4f}; eligible: {old_correct.sum()}/{len(old_correct)}", flush=True)
    print(f"Saved {out_csv} and summary.json", flush=True)


if __name__ == "__main__":
    main()
