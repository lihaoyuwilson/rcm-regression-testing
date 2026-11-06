"""Experiment 4: score decomposition, regression types, and RCM missed cases.

No inference, model download, or training: reads existing regression CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rcm.mechanism import (
    parse_eligible, score_arrays, flip_masks, metrics_by_type,
    subtype_discovery_at_global_budget, summarize_score_distributions,
    missed_examples,
)


def write_csv(path, entries):
    if not entries:
        raise ValueError("No records to write")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regressions", type=Path,
                        default=Path("outputs/update_seed42/old_test_regressions.csv"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("data/processed/cve_25_22/manifest.json"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/experiment4_seed42"))
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    old_count = int(manifest["old_class_count"])
    with args.regressions.open(newline="", encoding="utf-8") as f:
        source = list(csv.DictReader(f))
    rows = parse_eligible(source, old_count)
    scores = score_arrays(rows)
    masks = flip_masks(rows, old_count)
    types = metrics_by_type(masks, scores)
    global_budget = subtype_discovery_at_global_budget(masks, scores)
    distributions = summarize_score_distributions(masks, scores)
    names = {i: c for i, c in enumerate(manifest["old_cwes"])}
    missed = missed_examples(rows, masks, scores, focus_cwes=names)
    focus = {"CWE-77", "CWE-94", "CWE-284", "CWE-770", "CWE-787"}
    focus_missed = [r for r in missed if r["original_cwe"] in focus]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "global_budget_by_regression_type.csv", global_budget)
    write_csv(args.output_dir / "score_distributions.csv", distributions)
    write_csv(args.output_dir / "missed_flip_cases.csv", missed)
    if focus_missed:
        write_csv(args.output_dir / "focus_cwe_missed_cases.csv", focus_missed)
    summary = {
        "experiment": "mechanism diagnostics; exploratory single model update",
        "eligible_old_tests": len(rows),
        "negative_flips": int(masks["all_flips"].sum()),
        "old_to_incoming_flips": int(masks["old_to_incoming"].sum()),
        "old_to_old_flips": int(masks["old_to_old"].sum()),
        "score_decomposition": {
            "RCM": "A - B", "Incoming A": "max cosine(test, incoming train centroid)",
            "Own distance -B": "-cosine(test, own old train centroid)",
            "Softmax": "1 - (highest old-model probability - second highest)",
        },
        "ranking_by_type": types,
        "global_budget_by_type": global_budget,
        "missed_at_global_10pct": len(missed),
        "focus_class_missed_at_global_10pct": len(focus_missed),
        "caveats": [
            "Observational diagnostics do not prove causal mechanisms.",
            "Old-to-incoming and old-to-old subtype AUROC/AP compare each subtype against unchanged examples; competing flip subtype excluded.",
            "Operational budget counts are computed over ALL originally correct tests, with no subtype filtering.",
            "CWE focus classes were selected after inspecting earlier results (post hoc).",
            "Do not use these outcomes to tune a new score and then report it as an independent test.",
            "Different score distributions/scales should not be compared by raw mean values across methods.",
        ],
    }
    (args.output_dir / "mechanism_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Eligible old tests: {len(rows)} | all flips: {summary['negative_flips']} "
          f"| old→incoming: {summary['old_to_incoming_flips']} "
          f"| old→old: {summary['old_to_old_flips']}")
    for kind, outcome in types.items():
        print(f"\n{kind} (positives={outcome['positives']}, unchanged={outcome['unchanged']})")
        if outcome["metrics"]:
            for name, metrics in outcome["metrics"].items():
                print(f"  {name:16} AUROC={metrics['auroc']:.4f} "
                      f"AP={metrics['average_precision']:.4f} "
                      f"Recall@5%={metrics['recall_at_5pct']:.4f} "
                      f"Recall@10%={metrics['recall_at_10pct']:.4f}")
    print("\n10% GLOBAL budget, regressions found by type:")
    for record in global_budget:
        if record["budget_pct"] == 10:
            print(f"  {record['method']:16} "
                  f"incoming={record['old_to_incoming_found']}/{summary['old_to_incoming_flips']} "
                  f"old={record['old_to_old_found']}/{summary['old_to_old_flips']}")
    print(f"\nRCM missed at 10%: {len(missed)} "
          f"(focus CWE missed cases: {len(focus_missed)})")
    print("Results:", args.output_dir)


if __name__ == "__main__":
    main()
