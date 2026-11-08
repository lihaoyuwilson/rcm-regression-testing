"""Analyze RCM ranking against random, softmax margin and incoming similarity.

Uses a completed model update's old_test_regressions.csv; no model training.
Run: python -m scripts.evaluate_rq1
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rcm.evaluation import class_flip_report, ranking_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--regressions", type=Path, default=Path("outputs/update_seed42/old_test_regressions.csv"))
    p.add_argument("--manifest", type=Path, default=Path("data/processed/cve_25_22/manifest.json"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/rq1_seed42"))
    p.add_argument("--random-seed", type=int, default=3407)
    args = p.parse_args()
    with args.regressions.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Regression file is empty")
    ids = [r["cve_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated CVE IDs in regression table")
    y = np.asarray([int(r["true_label"]) for r in rows])
    old = np.asarray([int(r["old_correct"]) == 1 for r in rows])
    flips = np.asarray([int(r["negative_flip"]) == 1 for r in rows])
    updated = np.asarray([int(r["updated_prediction"]) for r in rows])
    if np.any(flips & ~old) or np.any(flips & (updated == y)):
        raise ValueError("Negative flip labels are inconsistent with old correctness or updated prediction")

    # Only originally correct samples are eligible for ranking negative flips.
    eligible = old
    rng = np.random.default_rng(args.random_seed)
    scores = {
        "RCM": np.asarray([float(r["rcm"]) for r in rows])[eligible],
        "Incoming similarity": np.asarray([float(r["incoming_similarity"]) for r in rows])[eligible],
        "Softmax margin risk": np.asarray([float(r["softmax_margin_risk"]) for r in rows])[eligible],
        "Random": rng.random(int(eligible.sum())),
    }
    results = {name: ranking_metrics(flips[eligible], score)
               for name, score in scores.items()}
    # Predicted culprit is only a hypothesis about the class a flip may land in.
    predicted_culprit = np.asarray([int(r["predicted_culprit"]) for r in rows])
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    old_count = int(manifest["old_class_count"])
    into_new = flips & (updated >= old_count)
    culprit = {
        "all_negative_flips": int(flips.sum()),
        "flips_into_incoming_classes": int(into_new.sum()),
        "flips_into_old_classes": int(np.sum(flips & ~into_new)),
        "predicted_culprit_top1_matches": int(np.sum(into_new & (predicted_culprit == updated))),
        "predicted_culprit_top1_accuracy_on_new_class_flips":
            float(np.mean(predicted_culprit[into_new] == updated[into_new]))
            if np.any(into_new) else None,
    }
    old_names = {i: c for i, c in enumerate(manifest["old_cwes"])}
    by_class = class_flip_report(y, old, flips, old_names)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "ranking_metrics.json").write_text(
        json.dumps({"metrics": results, "culprit_diagnostics": culprit,
                    "evaluation_population": "old-model-correct OLD test samples",
                    "warning": "Single-update pilot; do not infer generalizability without repeat runs."},
                   indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "class_flip_report.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(by_class[0]))
        writer.writeheader()
        writer.writerows(by_class)
    print("Eligible old test cases:", int(eligible.sum()), "| Negative flips:", int(flips.sum()))
    for name, m in results.items():
        print(f"{name:22} AUROC={m['auroc']:.4f} AP={m['average_precision']:.4f} "
              f"Recall@10%={m['recall_at_10pct']:.4f} Budget@80%={m['budget_for_80pct_flip_recall']:.4f}")
    print("Culprit summary:", culprit)
    print("Saved", args.output_dir / "ranking_metrics.json", "and class_flip_report.csv")


if __name__ == "__main__":
    main()
