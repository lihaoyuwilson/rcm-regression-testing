"""Compare saved class-incremental updates with a shared pre-update ranking."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from rcm.evaluation import ranking_metrics
from rcm.scoring import negative_flip_labels

METHODS = {
    "RCM": "rcm",
    "Softmax margin": "softmax_margin_risk",
    "Incoming similarity": "incoming_similarity",
    "Random": None,
}
HEADLINES = {
    "auroc": "AUROC",
    "average_precision": "Average precision",
    "recall_at_5pct": "Recall at 5% budget",
    "budget_for_80pct_flip_recall": "Budget for 80% recall",
}
COLORS = dict(zip(METHODS, ["#0072B2", "#D55E00", "#009E73", "#626B77"]))


def read_update(directory):
    config = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
    with (directory / "old_test_regressions.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    ids = [row["cve_id"] for row in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"{directory}: expected nonempty, unique CVE IDs")
    by_id = dict(zip(ids, rows))
    return config, by_id


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_plots(output, results, curves, test_count):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    budget = np.arange(test_count + 1) / test_count
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for method, by_seed in curves.items():
        values = np.stack(by_seed)
        for ax in axes:
            ax.plot(budget, values.mean(axis=0), label=method, color=COLORS[method])
            ax.fill_between(budget, values.min(axis=0), values.max(axis=0),
                            color=COLORS[method], alpha=0.15, linewidth=0)
    for ax, limit, title in zip(axes, [1, .2], ["Full budget", "First 20% of tests"]):
        ax.set(xlim=(0, limit), ylim=(0, 1), xlabel="Eligible tests run",
               ylabel="Negative flips found (recall)", title=title)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2)
    axes[0].legend(loc="lower right")
    fig.suptitle("Flip discovery across update seeds · line: mean, band: seed range")
    fig.savefig(output / "flip_discovery.png", dpi=200)
    plt.close(fig)

    seeds = list(dict.fromkeys(row["seed"] for row in results))
    positions = np.arange(len(seeds))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, (metric, title) in zip(axes.flat, HEADLINES.items()):
        for i, method in enumerate(METHODS):
            rows = [r for r in results if r["method"] == method]
            ax.scatter(positions + (i - 1.5) * .13, [r[metric] for r in rows],
                       label=method, color=COLORS[method], s=46)
        ax.set(xticks=positions, xticklabels=seeds, xlabel="Update seed", title=title)
        if metric in {"recall_at_5pct", "budget_for_80pct_flip_recall"}:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Ranking performance by update seed")
    fig.savefig(output / "ranking_by_seed.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-dirs", type=Path, nargs="+",
                        default=[Path(f"outputs/update_seed{s}") for s in (43, 44, 45)]) 
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/rq3_seed_comparison"))
    args = parser.parse_args()
    if len(args.update_dirs) < 2:
        parser.error("Supply at least two update directories.")

    runs = [read_update(directory) for directory in args.update_dirs]
    seeds = [config["seed"] for config, _ in runs]
    if len(set(seeds)) != len(seeds):
        parser.error("Update seeds must be unique.")
    reference_config, reference = runs[0]
    ids = list(reference)
    fixed_fields = ["true_label", "old_prediction", "old_correct", "predicted_culprit",
                    "own_similarity", *(field for field in METHODS.values() if field)]
    fixed_config = ("old_class_count", "incoming_class_count", "replay_fraction", "epochs",
                    "max_steps", "batch_size", "grad_accum", "max_length", "learning_rate",
                    "max_new_samples", "max_replay_samples")
    y = np.array([int(reference[cve]["true_label"]) for cve in ids])
    old = np.array([int(reference[cve]["old_prediction"]) for cve in ids])
    eligible = old == y
    if not np.array_equal(eligible, [int(reference[cve]["old_correct"]) for cve in ids]):
        raise ValueError("Saved old correctness differs from the old predictions.")
    n = int(eligible.sum())
    scores = {
        method: (np.array([float(reference[cve][field]) for cve in ids])[eligible]
                 if field else np.random.default_rng(3407).random(n))
        for method, field in METHODS.items()
    }
    orders = {method: np.argsort(-score, kind="stable") for method, score in scores.items()}
    results, deltas = [], []
    curves = {method: [] for method in METHODS}
    for config, by_id in runs:
        seed = config["seed"]
        if any(config[key] != reference_config[key] for key in fixed_config):
            raise ValueError(f"Seed {seed}: update settings differ from the reference.")
        if by_id.keys() != reference.keys() or any(
            by_id[cve][field] != reference[cve][field] for cve in ids for field in fixed_fields
        ):
            raise ValueError(f"Seed {seed}: old test cohort or pre-update scores differ.")
        updated = np.array([int(by_id[cve]["updated_prediction"]) for cve in ids])
        flips = negative_flip_labels(y, old, updated)
        if not np.array_equal(flips, [int(by_id[cve]["negative_flip"]) for cve in ids]):
            raise ValueError(f"Seed {seed}: saved negative flip flags disagree with predictions.")
        labels = flips[eligible]
        if not labels.any() or labels.all():
            raise ValueError(f"Seed {seed}: AUROC requires both flips and unchanged tests.")
        per_method = {method: ranking_metrics(labels, score) for method, score in scores.items()}
        for method, metrics in per_method.items():
            results.append({"seed": seed, "method": method, **metrics})
            curves[method].append(np.r_[0, np.cumsum(labels[orders[method]]) / labels.sum()])
        deltas.append({"seed": seed, **{
            metric: per_method["RCM"][metric] - per_method["Softmax margin"][metric]
            for metric in HEADLINES
        }})
        print(f"Seed {seed}: {labels.sum():,}/{n:,} flips ({labels.mean():.2%})")

    aggregate = []
    for method in [*METHODS, "RCM minus softmax"]:
        rows = deltas if method == "RCM minus softmax" else [r for r in results if r["method"] == method]
        for metric in HEADLINES:
            values = [r[metric] for r in rows]
            aggregate.append({"method": method, "metric": metric, "seeds": len(values),
                              "mean": mean(values), "sample_sd": stdev(values)})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_seed_metrics.csv", results)
    write_csv(args.output_dir / "paired_differences.csv", deltas)
    write_csv(args.output_dir / "aggregate_metrics.csv", aggregate)
    draw_plots(args.output_dir, results, curves, n)
    print(f"Saved comparison tables and plots to {args.output_dir}")


if __name__ == "__main__":
    main()
