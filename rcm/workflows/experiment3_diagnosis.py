"""Experiment 3: RCM regression diagnosis without retraining.

Recomputes frozen old-model embeddings for INCOMING training and OLD test
samples to recover Top-3 nearest incoming centroids, then evaluates destination
matches and class-level RCM–flip-rate association.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from rcm.analysis import topk_incoming, destination_metrics, class_risk_association
from rcm.workflows.score_preupdate import read_rows, extract, class_centroids


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/processed/cve_25_22"))
    p.add_argument("--old-model-dir", type=Path,
                   default=Path("outputs/old_cwe_seed42/best_model"))
    p.add_argument("--regressions", type=Path,
                   default=Path("outputs/update_seed42/old_test_regressions.csv"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/experiment3_seed42"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=256)
    args = p.parse_args()
    if args.batch_size < 1:
        raise ValueError("Positive batch size required")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    old_count = int(manifest["old_class_count"])
    incoming_count = int(manifest["incoming_class_count"])
    train_new = read_rows(args.data_dir / "train.csv", "new")
    test_old = read_rows(args.data_dir / "test.csv", "old")
    with args.regressions.open(encoding="utf-8", newline="") as f:
        outcomes = list(csv.DictReader(f))
    mapped = {r["cve_id"]: r for r in outcomes}
    if len(mapped) != len(outcomes) or set(mapped) != {r["cve_id"] for r in test_old}:
        raise ValueError("Regression CSV IDs differ from held-out old test rows")
    outcomes = [mapped[r["cve_id"]] for r in test_old]
    for row, actual in zip(test_old, outcomes):
        if int(actual["true_label"]) != row["label"]:
            raise ValueError("Mismatched true labels between test and regression CSV")
        expected_flip = (int(actual["old_correct"]) == 1 and
                         int(actual["updated_prediction"]) != row["label"])
        if int(actual["negative_flip"]) != int(expected_flip):
            raise ValueError("Incorrect stored negative-flip indicator")

    device = torch.device("mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Frozen model device: {device}; incoming train: {len(train_new)}; "
          f"old test: {len(test_old)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.old_model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.old_model_dir).to(device)
    if model.config.num_labels != old_count:
        raise ValueError("Old model checkpoint does not match manifest")
    model.eval()
    model.requires_grad_(False)

    incoming_ids = np.arange(old_count, old_count + incoming_count)
    z_train, _, _ = extract(model, tokenizer, train_new, device,
                            args.batch_size, args.max_length)
    centroids, counts = class_centroids(
        z_train, np.array([r["label"] for r in train_new]), incoming_ids.tolist())
    del z_train
    z_test, model_predictions, _ = extract(model, tokenizer, test_old, device,
                                           args.batch_size, args.max_length)
    if not np.array_equal(model_predictions,
                          np.array([int(r["old_prediction"]) for r in outcomes])):
        raise ValueError("Recomputed old predictions differ from saved pre-update CSV")
    ranked = topk_incoming(z_test, centroids, incoming_ids, k=3)
    stored_top1 = np.array([int(r["predicted_culprit"]) for r in outcomes])
    if not np.array_equal(ranked[:, 0], stored_top1):
        raise ValueError("Recomputed Top-1 culprit differs from original RCM scores")
    # Training-frequency prior is computed without any updated-model test labels.
    frequency_order = np.array(sorted(
        incoming_ids, key=lambda i: (-counts[str(i)], int(i))), dtype=int)
    flips = np.array([int(r["negative_flip"]) == 1 for r in outcomes])
    updated = np.array([int(r["updated_prediction"]) for r in outcomes])
    incoming_flip_mask = flips & (updated >= old_count)
    if not np.any(incoming_flip_mask):
        raise ValueError("No flips into incoming classes for destination evaluation")
    destination = destination_metrics(updated[incoming_flip_mask],
                                       ranked[incoming_flip_mask], old_count,
                                       frequency_order)

    true = np.array([int(r["true_label"]) for r in outcomes])
    old_ok = np.array([int(r["old_correct"]) == 1 for r in outcomes])
    risks = np.array([float(r["rcm"]) for r in outcomes])
    class_rows, class_stats = class_risk_association(
        true, old_ok, flips, risks, range(old_count))
    for row in class_rows:
        row["cwe_id"] = manifest["old_cwes"][row["class_id"]]

    # Choose examples that RCM assigns low priority but actually regressed.
    # This is a post-hoc review sample only, not an input for rank tuning.
    eligible_indices = np.flatnonzero(old_ok)
    eligible_order = np.argsort(-risks[eligible_indices], kind="stable")
    k10 = int(np.ceil(len(eligible_indices) * .10))
    selected = set(eligible_indices[eligible_order[:k10]].tolist())
    review = []
    for i, row in enumerate(outcomes):
        if not flips[i] or i in selected:
            continue
        true_id = int(row["true_label"])
        new_id = int(row["updated_prediction"])
        review.append({
            "cve_id": row["cve_id"],
            "original_cwe": manifest["old_cwes"][true_id],
            "updated_destination": (
                manifest["incoming_cwes"][new_id - old_count]
                if new_id >= old_count else manifest["old_cwes"][new_id]),
            "destination_is_incoming": int(new_id >= old_count),
            "rcm": float(row["rcm"]),
            "softmax_margin_risk": float(row["softmax_margin_risk"]),
            "top1_cwe": manifest["incoming_cwes"][ranked[i, 0] - old_count],
            "top2_cwe": manifest["incoming_cwes"][ranked[i, 1] - old_count],
            "top3_cwe": manifest["incoming_cwes"][ranked[i, 2] - old_count],
        })
    review.sort(key=lambda r: r["rcm"])
    # Most negative RCM first = the most strongly deprioritized flips.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "class_risk_association.csv", class_rows)
    write_csv(args.output_dir / "missed_flip_examples.csv", review)
    result = {
        "dataset": "CVE-to-CWE 25→47, seed 42",
        "incoming_train_class_counts": counts,
        "training_prior_top3_classes": [
            manifest["incoming_cwes"][int(i) - old_count] for i in frequency_order[:3]],
        "destination_evaluation": destination,
        "class_risk_correlation": class_stats,
        "rcm_missed_flips_at_global_10pct": len(review),
        "interpretation_limits": [
            "Top-1 RCM culprit and nearest incoming centroid are the same algorithm; do not present them as independent baselines.",
            "Class-frequency baselines use incoming TRAINING counts, not test destinations.",
            "A wrong prediction destination is not proof of a root cause.",
            "These statistics involve one update; replication is still required.",
            "The 10% review examples are chosen after observing outcomes, for diagnostics only.",
        ],
    }
    (args.output_dir / "diagnosis_summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "destination_evaluation": destination,
        "class_risk_correlation": class_stats,
        "rcm_missed_flips_at_global_10pct": len(review),
    }, indent=2), flush=True)
    print("Saved diagnostics to", args.output_dir)


if __name__ == "__main__":
    main()
