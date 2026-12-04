"""Shared multi-seed reporting for the RQ3 factors (replay, incoming classes, strategy).

Each factor level is run with the same update seeds. For every run we compute
the ranking metrics of each risk score on the tests the old model got right,
then report mean and sample SD over seeds, plus the paired RCM minus Softmax
difference per seed.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from rcm.evaluation import ranking_metrics
from rcm.hybrid_rankings import hybrid_scores, load_old_margin
from rcm.scoring import negative_flip_labels

METHODS = {
    "RCM": "rcm",
    "Softmax margin": "softmax_margin_risk",
    "Incoming similarity": "incoming_similarity",
    "Random": None,
}
METRICS = {
    "auroc": "AUROC",
    "average_precision": "Average precision",
    "recall_at_5pct": "Recall at 5% test budget",
    "budget_for_80pct_flip_recall": "Test budget for 80% recall",
}
# Added when the scores they need are available (see rcm.hybrid_rankings).
DERIVED = ("RCM3", "RCM + Softmax", "RCM3 + Softmax")
ALL_METHODS = (*METHODS, *DERIVED)
COLORS = dict(zip(ALL_METHODS, ["#0072B2", "#D55E00", "#009E73", "#626B77", "#B42351", "#8A4494", "#E69F00"]))


def evaluate_run(update, old_margin="default"):
    """Ranking metrics for one completed update directory.

    old_margin: {cve_id: C - B} from score_old_margin; "default" loads the seed-42 file if present.
    """
    update = Path(update)
    if old_margin == "default":
        old_margin = load_old_margin()
    config = json.loads((update / "run_config.json").read_text(encoding="utf-8"))
    summary = json.loads((update / "summary.json").read_text(encoding="utf-8"))
    with (update / "old_test_regressions.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    ids = [r["cve_id"] for r in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"{update}: expected unique CVE IDs.")
    y, old, new, saved_correct, saved_flips = (
        np.array([int(r[f]) for r in rows]) for f in
        ("true_label", "old_prediction", "updated_prediction", "old_correct", "negative_flip"))
    eligible = y == old
    flips = negative_flip_labels(y, old, new)
    if not np.array_equal(eligible, saved_correct) or not np.array_equal(flips, saved_flips):
        raise ValueError(f"{update}: saved correctness or flips disagree with predictions.")
    labels = flips[eligible]
    eligible_ids = sorted(i for i, e in zip(ids, eligible) if e)
    random_scores = dict(zip(eligible_ids, np.random.default_rng(3407).random(len(eligible_ids))))
    scores = {}
    for method, field in METHODS.items():
        if field is None:
            scores[method] = np.array([random_scores[i] for i, e in zip(ids, eligible) if e])
        elif field in rows[0]:
            scores[method] = np.array([float(r[field]) for r in rows])[eligible]
    if "RCM" in scores and "Softmax margin" in scores:
        ids_eligible = [i for i, e in zip(ids, eligible) if e]
        margin = ([old_margin[i] for i in ids_eligible]
                  if old_margin is not None and all(i in old_margin for i in ids_eligible) else None)
        scores.update(hybrid_scores(ids_eligible, scores["RCM"], scores["Softmax margin"], margin))
    rankings = {m: ranking_metrics(labels, s) for m, s in scores.items()} if labels.any() else {}
    apfd = {m: apfd_score(labels, s, eligible_ids_in_order(ids, eligible)) for m, s in scores.items()} \
        if labels.any() else {}
    cohort = tuple(sorted((r["cve_id"], r["true_label"], r["old_prediction"]) for r in rows))
    return {
        "config": config, "cohort": cohort, "rankings": rankings, "apfd": apfd,
        "eligible_tests": int(eligible.sum()), "negative_flips": int(labels.sum()),
        "flip_rate": float(labels.mean()),
        "updated_old_accuracy": summary.get("updated_old_accuracy"),
        "updated_new_accuracy": summary.get("updated_new_accuracy"),
        "mean_rcm": float(scores["RCM"].mean()) if "RCM" in scores else None,
    }


def eligible_ids_in_order(ids, eligible):
    return [i for i, e in zip(ids, eligible) if e]


def apfd_score(labels, scores, ids):
    """APFD as in scripts/analyze_rq2_apfd.py: rank by score (ties by CVE ID), then
    1 - sum(flip positions) / (n * m) + 1 / (2n)."""
    from rcm.experiments.metrics import stable_order
    order = stable_order(scores, ids)
    flips = np.asarray(labels, dtype=int)[order]
    n, m = len(flips), int(flips.sum())
    positions = np.flatnonzero(flips == 1) + 1
    return float(1 - positions.sum() / (n * m) + 1 / (2 * n))


def _sd(values):
    return stdev(values) if len(values) > 1 else None


def summarise(factor, levels, runs, output, xlabel, title):
    """runs: {(level, seed): evaluate_run(...)}; levels: ordered level labels."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cohorts = {r["cohort"] for r in runs.values()}
    if len(cohorts) != 1:
        raise ValueError("Runs do not share the same old-class test cohort and old predictions.")
    run_rows, metric_rows, paired_rows, aggregate_rows = [], [], [], []
    for (level, seed), run in sorted(runs.items(), key=lambda kv: (levels.index(kv[0][0]), kv[0][1])):
        run_rows.append({factor: level, "seed": seed, **{k: run[k] for k in (
            "eligible_tests", "negative_flips", "flip_rate", "updated_old_accuracy",
            "updated_new_accuracy", "mean_rcm")}})
        for method, result in run["rankings"].items():
            metric_rows.append({factor: level, "seed": seed, "method": method,
                                **{k: result.get(k) for k in METRICS}})
        if {"RCM", "Softmax margin"} <= set(run["rankings"]):
            paired_rows.append({factor: level, "seed": seed, **{
                k: run["rankings"]["RCM"][k] - run["rankings"]["Softmax margin"][k] for k in METRICS}})
    for level in levels:
        seeds = sorted(s for (l, s) in runs if l == level)
        if not seeds:
            continue
        flips = [runs[(level, s)]["flip_rate"] for s in seeds]
        aggregate_rows.append({factor: level, "method": "(flip rate)", "metric": "flip_rate",
                               "seeds": " ".join(map(str, seeds)), "mean": mean(flips), "sd": _sd(flips)})
        for method in ALL_METHODS:
            for key in METRICS:
                values = [r[key] for r in metric_rows
                          if r[factor] == level and r["method"] == method and r[key] is not None]
                if values:
                    aggregate_rows.append({factor: level, "method": method, "metric": key,
                                           "seeds": " ".join(map(str, seeds)),
                                           "mean": mean(values), "sd": _sd(values)})
        for key in METRICS:
            values = [r[key] for r in paired_rows if r[factor] == level]
            if values:
                aggregate_rows.append({factor: level, "method": "RCM minus Softmax", "metric": key,
                                       "seeds": " ".join(map(str, seeds)),
                                       "mean": mean(values), "sd": _sd(values)})
    for name, rows in [("runs.csv", run_rows), ("ranking_metrics.csv", metric_rows),
                       ("paired_differences.csv", paired_rows), ("aggregate_metrics.csv", aggregate_rows)]:
        if rows:
            with (output / name).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    _plot(output / f"{factor}_comparison.png", factor, levels, aggregate_rows, xlabel, title)
    _print(factor, levels, aggregate_rows)
    return aggregate_rows


def _value(rows, factor, level, method, metric):
    for r in rows:
        if r[factor] == level and r["method"] == method and r["metric"] == metric:
            return r["mean"], r["sd"] or 0.0
    return None


def _plot(path, factor, levels, rows, xlabel, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    present = [l for l in levels if _value(rows, factor, l, "(flip rate)", "flip_rate")]
    x = np.arange(len(present))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    flip = [_value(rows, factor, l, "(flip rate)", "flip_rate") for l in present]
    axes[0, 0].errorbar(x, [m for m, _ in flip], yerr=[s for _, s in flip], fmt="o-", color="0.25", capsize=3)
    axes[0, 0].set_title("Negative flip rate")
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    for ax, key in zip(list(axes.flat)[1:], ("auroc", "recall_at_5pct", "budget_for_80pct_flip_recall")):
        for i, method in enumerate(ALL_METHODS):
            points = [_value(rows, factor, l, method, key) for l in present]
            if not any(points):
                continue
            offset = (i - 3) * 0.06
            ax.errorbar(x + offset, [p[0] if p else np.nan for p in points],
                        yerr=[p[1] if p else 0 for p in points], fmt="o-", capsize=3,
                        color=COLORS[method], label=method, markersize=4)
        ax.set_title(METRICS[key])
        if key != "auroc":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes.flat:
        ax.set(xticks=x, xticklabels=[str(l) for l in present], xlabel=xlabel)
        ax.grid(alpha=.2)
    axes[0, 1].legend(fontsize=8)
    fig.suptitle(f"{title} · mean ± SD over update seeds")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _print(factor, levels, rows):
    print(f"{factor:>24} {'flip rate':>12} {'R@5% RCM':>14} {'R@5% Softmax':>14} {'AUROC RCM':>12} {'AUROC Softmax':>14}")
    for level in levels:
        cells = [_value(rows, factor, level, *mm) for mm in (
            ("(flip rate)", "flip_rate"), ("RCM", "recall_at_5pct"), ("Softmax margin", "recall_at_5pct"),
            ("RCM", "auroc"), ("Softmax margin", "auroc"))]
        if cells[0] is None:
            continue
        text = [f"{m:.1%}±{s:.1%}" if i < 3 else f"{m:.3f}±{s:.3f}" for i, (m, s) in
                enumerate(c if c else (float("nan"), 0) for c in cells)]
        print(f"{str(level):>24} " + " ".join(f"{t:>13}" for t in text))
