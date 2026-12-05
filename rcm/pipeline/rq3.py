"""RQ3: how do update conditions change negative flips and the rankings?

Each factor changes one setting from the seed-42 base run: replay fraction,
number of incoming classes, and training strategy. The update-seed factor is
reported with RQ1.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from scipy.stats import kendalltau

from .tables import factor_figure, levels, long_rows, markdown_table, summary_rows, write_csv

FACTORS = {
    "replay_fraction": ("Old training data replayed", "Replay fraction (22 incoming classes, seed 42)"),
    "incoming": ("Incoming CWE classes", "Number of incoming classes (5% replay, seed 42)"),
    "strategy": ("Training strategy", "Training strategy (22 incoming classes, seed 42)"),
}


def change_level_correlation(results):
    """Kendall tau-b between a run's mean pre-update RCM and its flip rate, over the incoming sweep."""
    points = []
    for run, result in results.values():
        if "incoming" in run.factors:
            data = result["run"]
            points.append((run.incoming, float(mean(data["scores"]["rcm"])), float(data["flips"].mean())))
    points.sort()
    if len(points) < 3:
        return {"runs": len(points), "tau_b": None, "p_value": None}
    tau = kendalltau([p[1] for p in points], [p[2] for p in points])
    return {"runs": len(points), "tau_b": float(tau.statistic), "p_value": float(tau.pvalue),
            "points": [dict(incoming=p[0], mean_rcm=p[1], flip_rate=p[2]) for p in points]}


def bootstrap_section(cfg, results, out):
    """Paired bootstrap 95% CIs of the key method differences, for every run."""
    from .robustness import describe
    from .uncertainty import paired_bootstrap
    settings = cfg.get("evaluation", {}).get("bootstrap", {"replicates": 1000, "seed": 3407})
    rows = []
    for run_spec, result in results.values():
        for row in paired_bootstrap(result["run"], settings["replicates"], settings["seed"]):
            rows.append({"run": describe(run_spec), **row})
    write_csv(out / "bootstrap_ci.csv", rows)
    if not rows:
        return []
    cell = lambda r, k, scale, fmt: (f"{scale * r[k]:{fmt}} [{scale * r[k + '_ci_lower']:{fmt}}, "
                                     f"{scale * r[k + '_ci_upper']:{fmt}}]" + ("" if r[k + "_excludes_zero"] else " ns"))
    lines = ["## Uncertainty: paired bootstrap 95% confidence intervals per run", "",
             f"Each run's eligible tests resampled with replacement {settings['replicates']} times (seed "
             f"{settings['seed']}); both methods are scored on the same resample. Recall@5% in percentage points. "
             "ns = the interval includes 0. These intervals cover test-set sampling only, not training randomness.", ""]
    for comparison in dict.fromkeys(r["comparison"] for r in rows):
        lines += [f"**{comparison}**", "", "| Run | Recall@5% (pp) | APFD | AUROC |", "|---|---|---|---|"]
        lines += [f"| {r['run']} | {cell(r, 'recall_at_5pct', 100, '+.1f')} | {cell(r, 'apfd', 1, '+.3f')} | "
                  f"{cell(r, 'auroc', 1, '+.3f')} |" for r in rows if r["comparison"] == comparison]
        lines.append("")
    return lines


def run(cfg, results):
    out = Path(cfg["results"]) / "rq3"
    text = ["# RQ3: robustness to update conditions and generalization", ""]
    for factor, (xlabel, title) in FACTORS.items():
        order = levels(cfg, factor)
        rows = long_rows(results, factor)
        summary = summary_rows(rows, factor, order)
        write_csv(out / f"{factor}_per_run.csv", rows)
        write_csv(out / f"{factor}_summary.csv", summary)
        if summary:
            factor_figure(out / f"{factor}.png", summary, factor, order, xlabel, title)
        text += [f"## {title}", "", markdown_table(summary, factor), ""]
    correlation = change_level_correlation(results)
    (out / "incoming_change_correlation.json").write_text(json.dumps(correlation, indent=2) + "\n")
    text += ["Mean pre-update RCM vs flip rate across incoming-class runs: "
             f"Kendall tau-b = {correlation['tau_b']}, p = {correlation['p_value']} ({correlation['runs']} runs)", ""]
    from . import robustness
    text += robustness.run(cfg, results) + [""]
    text += bootstrap_section(cfg, results, out)
    gen = out / "generalization_cifar100" / "README.md"
    if gen.is_file():
        text += ["## Generalization: CIFAR-100 (Leo)", "", gen.read_text().replace("\n# ", "\n### ").replace("# ", "### ", 1)]
    (out / "README.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))
