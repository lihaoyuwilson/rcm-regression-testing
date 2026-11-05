"""Generate RQ1 budget-sensitivity curves and per-CWE negative-flip analysis.

Input: outputs/update_seed42/old_test_regressions.csv and the dataset manifest
Outputs: CSVs, JSON summaries, and two PNG/SVG publication-ready plots.
This script never trains a model.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rcm.diagnostics import (
    BUDGETS, destination_summary, find_budget_advantage_regions,
    per_class_diagnostics, rank_order, recall_at_budget,
)


def save_csv(path, records):
    if not records:
        raise ValueError("Cannot save an empty report")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def draw_budget_plot(path, lines, flips, n, *, detailed=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    x = np.arange(n + 1) / n * 100
    for method, order in lines.items():
        y = np.r_[0, np.cumsum(flips[order]) / flips.sum()] * 100
        ax.plot(x, y, label=method, linewidth=2.0, alpha=0.93)
    ax.plot([0, 100], [0, 100], color="gray", linestyle=":", linewidth=1,
            label="Expected random")
    if detailed:
        ax.set_xlim(0, 20)
        ax.set_ylim(bottom=0)
    else:
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
    ax.set_xlabel("Test budget (% of originally correct old tests)")
    ax.set_ylabel("Negative flips discovered (%)")
    ax.set_title("Regression discovery: 25→47 CWE update (seed 42)")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=180)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def draw_class_plot(path, class_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = sorted(class_rows, key=lambda row: row["negative_flips"], reverse=True)
    names = [r["cwe_id"] for r in ordered]
    counts = [r["negative_flips"] for r in ordered]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(names, counts)
    ax.set_title("Negative flips by original CWE (25→47 update, seed 42)")
    ax.set_xlabel("Original CWE (descending flip count)")
    ax.set_ylabel("Negative flips (count)")
    ax.tick_params(axis="x", rotation=65)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=180)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--regressions", type=Path,
                   default=Path("outputs/update_seed42/old_test_regressions.csv"))
    p.add_argument("--manifest", type=Path,
                   default=Path("data/processed/cve_25_22/manifest.json"))
    p.add_argument("--output-dir", type=Path,
                   default=Path("outputs/diagnostics_seed42"))
    p.add_argument("--random-seed", type=int, default=3407)
    p.add_argument("--class-budget", type=int, default=10,
                   help="Global percent test budget for per-class discovery")
    args = p.parse_args()
    with args.regressions.open(newline="", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    if not all_rows:
        raise ValueError("Regression CSV is empty")
    if len({r["cve_id"] for r in all_rows}) != len(all_rows):
        raise ValueError("Duplicate CVE identifiers in regression CSV")
    for r in all_rows:
        if int(r["negative_flip"]) and not int(r["old_correct"]):
            raise ValueError("Negative flip attached to originally incorrect sample")
        if int(r["negative_flip"]) and int(r["updated_prediction"]) == int(r["true_label"]):
            raise ValueError("Inconsistent flip label and updated prediction")
    rows = [r for r in all_rows if int(r["old_correct"]) == 1]
    flips = np.asarray([int(r["negative_flip"]) for r in rows], dtype=bool)
    n, positive = len(rows), int(flips.sum())
    if n == 0 or positive == 0:
        raise ValueError("Need originally correct test cases and observed negative flips")
    risk = {
        "RCM": np.asarray([float(r["rcm"]) for r in rows]),
        "Softmax margin risk": np.asarray([float(r["softmax_margin_risk"]) for r in rows]),
        "Incoming similarity": np.asarray([float(r["incoming_similarity"]) for r in rows]),
        "Random": np.random.default_rng(args.random_seed).random(n),
    }
    orders = {name: rank_order(values) for name, values in risk.items()}
    budget_rows = []
    for pct in range(1, 101):
        for method, order in orders.items():
            budget_rows.append({"budget_pct": pct, "method": method,
                                **recall_at_budget(flips, order, pct)})
    checkpoint_rows = []
    for pct in BUDGETS:
        entry = {"budget_pct": pct, "tests_run": max(1, int(np.ceil(n * pct / 100)))}
        for method, order in orders.items():
            data = recall_at_budget(flips, order, pct)
            key = method.lower().replace(" ", "_")
            entry[key + "_recall"] = data["recall"]
            entry[key + "_flips_found"] = data["flips_found"]
        entry["rcm_minus_softmax_recall"] = entry["rcm_recall"] - entry["softmax_margin_risk_recall"]
        entry["rcm_minus_softmax_flips"] = entry["rcm_flips_found"] - entry["softmax_margin_risk_flips_found"]
        checkpoint_rows.append(entry)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    old_count = int(manifest["old_class_count"])
    label_names = {i: cwe for i, cwe in enumerate(manifest["old_cwes"])}
    per_class = per_class_diagnostics(rows, orders, label_names,
                                      budget_pct=args.class_budget)
    # Two rankings can trade places repeatedly across budgets. Report intervals
    # observed at every integer budget percentage, not a single crossover.
    regions = find_budget_advantage_regions(flips, orders["RCM"],
                                             orders["Softmax margin risk"])
    summary = {
        "eligible_old_tests": n, "negative_flips": positive,
        "negative_flip_prevalence": positive / n,
        "budget_definition": "ceil(eligible originally correct old tests × budget fraction)",
        "curve_resolution": "all integer percentages 1..100; plots use each test rank",
        "budget_checkpoints": checkpoint_rows,
        "rcm_vs_softmax_advantage_regions": regions,
        "highest_flip_count_classes": sorted(per_class, key=lambda r: r["negative_flips"], reverse=True)[:10],
        "highest_flip_rate_classes_min_20_eligible": sorted(
            (r for r in per_class if r["originally_correct"] >= 20),
            key=lambda r: r["conditional_flip_rate"], reverse=True)[:10],
        "destination_diagnostics": destination_summary(all_rows, old_count),
        "cautions": [
            "Class flip rate is conditioned on original-model correctness; class recall alone is not flip rate.",
            "Per-class top-budget recall uses the globally selected test suite, not separate within-class budgets.",
            "A destination CWE is not proof of a causal source of regression.",
            "Single-seed exploratory analysis; confidence intervals and update-level replication remain needed.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(args.output_dir / "budget_curves.csv", budget_rows)
    save_csv(args.output_dir / "budget_checkpoints.csv", checkpoint_rows)
    save_csv(args.output_dir / "per_class_diagnostics.csv", per_class)
    (args.output_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    draw_budget_plot(args.output_dir / "budget_curve_full", orders, flips, n)
    draw_budget_plot(args.output_dir / "budget_curve_early", orders, flips, n, detailed=True)
    draw_class_plot(args.output_dir / "negative_flips_by_cwe", per_class)
    print(f"Eligible: {n} | Negative flips: {positive} | Class budget: {args.class_budget}%")
    print("\nBudget sensitivity (positive numbers favor RCM over softmax):")
    for r in checkpoint_rows:
        print(f"{r['budget_pct']:>3}% | RCM {r['rcm_recall']:.2%} | "
              f"softmax {r['softmax_margin_risk_recall']:.2%} | "
              f"Δ flips {r['rcm_minus_softmax_flips']:+d}")
    print("\nMost affected original CWEs (flip count, conditional flip rate):")
    for r in summary["highest_flip_count_classes"][:8]:
        print(f"{r['cwe_id']:>9} | {r['negative_flips']:>4} | {r['conditional_flip_rate']:.1%}")
    print("\nSaved analyses and plots in", args.output_dir)


if __name__ == "__main__":
    main()
