"""Compare the seed-42 replay sweep and save one figure."""

import csv
import json
from pathlib import Path

import matplotlib

from rcm.evaluation import ranking_metrics
from scripts.sweep_replay import RUNS


def main():
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    outputs = Path("outputs")
    methods = {"RCM": "rcm", "Softmax margin": "softmax_margin_risk"}
    metrics = [("auroc", "AUROC"), ("recall_at_5pct", "Recall at 5% test budget"),
               ("budget_for_80pct_flip_recall", "Test budget for 80% recall")]
    rates, rankings = [], []
    reference = None
    print(f"{'Replay':>7} {'Flips':>7} {'Flip rate':>10} {'Incoming accuracy':>18}")
    for name, fraction in RUNS.items():
        run = outputs / name
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        with (run / "old_test_regressions.csv").open(newline="", encoding="utf-8") as stream:
            rows = [row for row in csv.DictReader(stream) if row["old_correct"] == "1"]
        fixed_scores = [(row["cve_id"], *(row[field] for field in methods.values())) for row in rows]
        if reference is None:
            reference = fixed_scores
        elif fixed_scores != reference:
            raise ValueError(f"{name}: eligible test IDs or pre-update scores differ.")
        flips = [int(row["negative_flip"]) for row in rows]
        rate = sum(flips) / len(flips)
        rates.append(rate)
        rankings.append({
            method: ranking_metrics(flips, [float(row[field]) for row in rows])
            for method, field in methods.items()
        })
        print(f"{float(fraction):>7.1%} {sum(flips):>7,} {rate:>10.2%} "
              f"{summary['updated_new_accuracy']:>18.2%}")

    budgets = [100 * float(fraction) for fraction in RUNS.values()]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    ax = axes.flat[0]
    ax.plot(budgets, rates, "o-", color="0.25")
    ax.set_title("Negative flip rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax, (key, title) in zip(list(axes.flat)[1:], metrics):
        for method in methods:
            ax.plot(budgets, [run[method][key] for run in rankings], "o-", label=method)
        ax.set_title(title)
        if key != "auroc":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes.flat:
        ax.set(xlabel="Old training data replayed", xticks=budgets)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=1))
        ax.grid(alpha=.2)
    axes[0, 1].legend()
    fig.suptitle("Replay budget comparison · update seed 42")
    path = outputs / "replay_comparison.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
