"""Seed-level tables and plots; repeated predictions are never pooled."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from .artifacts import write_csv, write_json
from .metrics import METRICS


def aggregate(results, output, *, smoke=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    individual, curves = [], []
    for condition, metrics, training in results:
        base = {k: condition[k] for k in ("incoming_count", "requested_percentage", "actual_percentage",
                                          "strategy", "update_seed", "control")}
        row = dict(base, **metrics["behavior"],
                   training_steps=training["actual_training_steps"],
                   examples_processed=training["examples_processed"], selected_epoch=training["selected_epoch"],
                   runtime_seconds=training["runtime_seconds"],
                   integration_check_only=smoke)
        for method in ("rcm", "softmax"):
            for name in METRICS:
                row[f"{method}_{name}"] = metrics["ranking"][method][name]
        for name in METRICS:
            row[f"delta_{name}"] = metrics["ranking"]["delta_rcm_minus_softmax"][name]
        row["delta_recall_at_5pct_pp"] = (100 * row["delta_recall_at_5pct"]
                                              if row["delta_recall_at_5pct"] is not None else None)
        individual.append(row)
        curves.extend({**base, **point} for point in metrics["ranking"]["comparisons"])
    groups = defaultdict(list)
    for row in individual:
        groups[(row["incoming_count"], row["strategy"], row["control"])].append(row)
    summaries = []
    numeric = [k for k in individual[0] if k not in (
        "incoming_count", "requested_percentage", "actual_percentage", "strategy", "update_seed", "control", "integration_check_only")] if individual else []
    for (count, strategy, control), rows in groups.items():
        base = dict(incoming_count=count, strategy=strategy, control=control,
                    requested_percentage=rows[0]["requested_percentage"], actual_percentage=rows[0]["actual_percentage"],
                    runs=len(rows), update_seeds=[r["update_seed"] for r in rows], integration_check_only=smoke)
        for metric in numeric:
            vals = [r[metric] for r in rows if r[metric] is not None]
            base[metric + "_defined_runs"] = len(vals)
            base[metric + "_mean"] = float(np.mean(vals)) if vals else None
            base[metric + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        summaries.append(base)
    write_json(output / "individual.json", individual)
    write_csv(output / "individual.csv", individual)
    write_json(output / "aggregate.json", dict(
        note="Paired differences computed within runs; means/sample SD across update seeds. Null runs retained with defined-run counts. No pooled predictions.",
        primary_metric="Recall@5%", integration_check_only=smoke, groups=summaries))
    write_csv(output / "aggregate.csv", summaries)
    write_csv(output / "budget_comparisons.csv", curves)
    budget_groups = defaultdict(list)
    for row in curves:
        budget_groups[(row["incoming_count"], row["strategy"], row["control"], row["budget_pct"])].append(row)
    budget_summary = []
    for (count, strategy, control, budget), group in budget_groups.items():
        row = dict(incoming_count=count, strategy=strategy, control=control, budget_pct=budget, runs=len(group))
        for metric in ("tests_selected", "rcm_regressions_found", "softmax_regressions_found",
                       "rcm_recall", "softmax_recall", "rcm_precision", "softmax_precision",
                       "recall_difference_pp", "additional_regressions"):
            vals = [r[metric] for r in group if r[metric] is not None]
            row[metric + "_defined_runs"] = len(vals)
            row[metric + "_mean"] = float(np.mean(vals)) if vals else None
            row[metric + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        budget_summary.append(row)
    write_csv(output / "budget_aggregate.csv", budget_summary)
    write_json(output / "budget_aggregate.json", budget_summary)
    if individual:
        plot_results(individual, curves, output, smoke=smoke)
    return individual, summaries


def plot_results(rows, curves, output, *, smoke=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = sorted({(r["incoming_count"], r["strategy"], r["control"]) for r in rows})
    suffix = " — " + ", ".join(sorted({r["control"] for r in rows}))
    if smoke:
        suffix += " — INTEGRATION CHECK ONLY"

    def label(group):
        count, strategy, control = group
        row = next(r for r in rows if (r["incoming_count"], r["strategy"], r["control"]) == group)
        requested = row["requested_percentage"]
        return f"+{count} classes: {row['actual_percentage']:g}% actual" + (
            f", {requested:g}% requested" if requested is not None else ", explicit/reference") + f"\n{strategy}\n{control}"

    fig, axes = plt.subplots(len(groups), 1, figsize=(8, max(4, 3.4 * len(groups))), squeeze=False)
    for ax, group in zip(axes.flat, groups):
        subset = [r for r in curves if (r["incoming_count"], r["strategy"], r["control"]) == group]
        for method, color in (("rcm", "tab:blue"), ("softmax", "tab:orange")):
            for seed in sorted({r["update_seed"] for r in subset}):
                points = sorted([r for r in subset if r["update_seed"] == seed], key=lambda r: r["budget_pct"])
                ax.plot([r["budget_pct"] for r in points],
                        [100 * r[method + "_recall"] if r[method + "_recall"] is not None else np.nan for r in points],
                        color=color, alpha=.25, marker=".", label=f"{method} seed {seed}")
            means = []
            budgets = sorted({r["budget_pct"] for r in subset})
            for b in budgets:
                vals = [r[method + "_recall"] for r in subset if r["budget_pct"] == b and r[method + "_recall"] is not None]
                means.append(100 * np.mean(vals) if vals else np.nan)
            ax.plot(budgets, means, color=color, linewidth=2, label=f"{method} mean")
        ax.set(title=label(group), xlabel="Testing budget (% of V0-correct old tests)", ylabel="Regression recall (%)", ylim=(0, 102))
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Fixed pre-update rankings" + suffix)
    fig.tight_layout()
    fig.savefig(output / "recall_vs_budget.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, budget in zip(axes, (5, 10)):
        for strategy in sorted({r["strategy"] for r in rows}):
            for method in ("rcm", "softmax"):
                selected = [r for r in rows if r["strategy"] == strategy]
                key = f"{method}_recall_at_{budget}pct"
                # Public plotting API keeps colors consistent for individual points and means.
                line, = ax.plot([], [], label=f"{strategy}: {method}")
                color = line.get_color()
                ax.scatter([r["incoming_count"] for r in selected],
                           [100 * r[key] if r[key] is not None else np.nan for r in selected], color=color, alpha=.45, s=25)
                counts = sorted({r["incoming_count"] for r in selected})
                means, stds = [], []
                for count in counts:
                    values = [100 * r[key] for r in selected if r["incoming_count"] == count and r[key] is not None]
                    means.append(np.mean(values) if values else np.nan)
                    stds.append(np.std(values, ddof=1) if len(values) > 1 else 0)
                ax.errorbar(counts, means, yerr=stds, color=color, marker="o", capsize=3)
        ax.set(title=f"Recall@{budget}%", xlabel="Incoming class count", ylabel="Regression recall (%)", ylim=(0, 102))
        counts = sorted({r["incoming_count"] for r in rows})
        tick_labels = []
        for count in counts:
            r = next(r for r in rows if r["incoming_count"] == count)
            req = r["requested_percentage"]
            tick_labels.append(f"{count}\n{r['actual_percentage']:g}% actual" + (f"\n{req:g}% requested" if req is not None else "\nexplicit/reference"))
        ax.set_xticks(counts, tick_labels)
        ax.legend(fontsize=6)
    fig.suptitle("Individuals and means ± sample SD across update seeds" + suffix)
    fig.tight_layout()
    fig.savefig(output / "recall_vs_class_count.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(9, len(groups) * 1.6), 6))
    for i, group in enumerate(groups):
        selected = [r for r in rows if (r["incoming_count"], r["strategy"], r["control"]) == group]
        values = [r["delta_recall_at_5pct_pp"] for r in selected if r["delta_recall_at_5pct_pp"] is not None]
        for j, r in enumerate(selected):
            if r["delta_recall_at_5pct_pp"] is not None:
                ax.scatter(i + (j - (len(selected) - 1) / 2) * .08, r["delta_recall_at_5pct_pp"], label=f"seed {r['update_seed']}" if i == 0 else None)
        if values:
            ax.errorbar(i, np.mean(values), yerr=np.std(values, ddof=1) if len(values) > 1 else 0, fmt="k_", capsize=4)
    ax.axhline(0, color="gray", linewidth=1)
    ax.set_xticks(range(len(groups)), [label(g) for g in groups], rotation=35, ha="right", fontsize=7)
    ax.set(ylabel="RCM − Softmax Recall@5% (percentage points)", title="Paired differences: individuals and seed mean ± SD" + suffix)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "paired_strategy_differences.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(max(10, len(groups) * 1.5), 10))
    for ax, keys in zip(axes, [("negative_flip_rate_all_old", "negative_flip_rate_previously_correct"),
                               ("v0_old_accuracy", "v1_old_accuracy", "v1_incoming_accuracy")]):
        for offset, key in enumerate(keys):
            for i, group in enumerate(groups):
                vals = [100 * r[key] for r in rows if (r["incoming_count"], r["strategy"], r["control"]) == group and r[key] is not None]
                x = i + (offset - (len(keys) - 1) / 2) * .2
                color = f"C{offset}"
                ax.scatter([x] * len(vals), vals, color=color, alpha=.4, s=18)
                if vals:
                    ax.errorbar(x, np.mean(vals), yerr=np.std(vals, ddof=1) if len(vals) > 1 else 0,
                                fmt="_", color=color, capsize=3, label=key if i == 0 else None)
        ax.set_xticks(range(len(groups)), [label(g) for g in groups], rotation=30, ha="right", fontsize=7)
        ax.set(ylabel="Percent", ylim=(0, 102))
        ax.legend(fontsize=8)
    fig.suptitle("Model behavior: individuals and seed mean ± SD" + suffix)
    fig.tight_layout()
    fig.savefig(output / "model_behavior.png", dpi=150)
    plt.close(fig)
