"""Tables and figures shared by the RQ reports."""
from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .config import level
from .methods import METHODS, NAMES
from .metrics import METRICS

COLORS = dict(zip(METHODS, ["#0072B2", "#B42351", "#D55E00", "#8A4494", "#E69F00", "#009E73", "#626B77"]))
FLIP_RATE = "flip_rate"


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def long_rows(results, factor):
    """One row per (run in this factor, method) with every metric."""
    rows = []
    for run, result in results.values():
        if factor not in run.factors:
            continue
        for method, m in result["metrics"].items():
            rows.append({factor: level(run, factor), "seed": run.seed, "method": method, "name": NAMES[method],
                         **{k: m[k] for k in ("eligible_tests", "negative_flips", FLIP_RATE, *METRICS)}})
    return rows


def levels(cfg, factor):
    from .config import level as lv, run_for
    base = cfg["base"]
    out = []
    for value in cfg["factors"][factor]:
        kwargs = dict(seed=base["seed"], incoming=base["incoming"], replay_fraction=base["replay_fraction"],
                      strategy=base["strategy"])
        kwargs[{"seed": "seed", "replay_fraction": "replay_fraction", "incoming": "incoming",
                "strategy": "strategy"}[factor]] = value
        if kwargs["strategy"] != "replay_continuation":
            kwargs["replay_fraction"] = cfg["strategies"][kwargs["strategy"]]["replay_fraction"]
        out.append(lv(run_for(cfg, **kwargs), factor))
    return out


def summary_rows(rows, factor, order):
    """Mean (and SD when several seeds) per level and method, plus paired differences."""
    out = []
    for value in order:
        here = [r for r in rows if r[factor] == value]
        if not here:
            continue
        seeds = sorted({r["seed"] for r in here})
        for method in METHODS:
            m_rows = [r for r in here if r["method"] == method]
            if not m_rows:
                continue
            row = {factor: value, "method": method, "name": NAMES[method], "seeds": " ".join(map(str, seeds))}
            for key in (FLIP_RATE, *METRICS):
                values = [r[key] for r in m_rows if r[key] is not None]
                row[key] = mean(values) if values else None
                if len(values) > 1:
                    row[f"{key}_sd"] = stdev(values)
            out.append(row)
        for a, b in (("rcm", "softmax_margin"), ("hybrid_rcm_softmax", "softmax_margin"),
                     ("hybrid_extended_softmax", "hybrid_rcm_softmax")):
            pairs = [(x, y) for x in here if x["method"] == a for y in here
                     if y["method"] == b and y["seed"] == x["seed"]]
            if not pairs:
                continue
            row = {factor: value, "method": f"{a} - {b}", "name": f"{NAMES[a]} minus {NAMES[b]}",
                   "seeds": " ".join(str(x["seed"]) for x, _ in pairs)}
            for key in METRICS:
                diffs = [x[key] - y[key] for x, y in pairs if x[key] is not None and y[key] is not None]
                row[key] = mean(diffs) if diffs else None
                if len(diffs) > 1:
                    row[f"{key}_sd"] = stdev(diffs)
            out.append(row)
    return out


def factor_figure(path, summary, factor, order, xlabel, title,
                  metrics=("recall_at_5pct", "apfd", "auroc", "budget_for_80pct_recall")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    present = [v for v in order if any(r[factor] == v for r in summary)]
    x = np.arange(len(present))
    fig, axes = plt.subplots(1, len(metrics) + 1, figsize=(4.2 * (len(metrics) + 1), 4), layout="constrained")
    flip = [next((r[FLIP_RATE] for r in summary if r[factor] == v and r["method"] == "rcm"), np.nan) for v in present]
    axes[0].plot(x, flip, "o-", color="0.25")
    axes[0].set_title("Negative flip rate")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    for ax, key in zip(axes[1:], metrics):
        for method in METHODS:
            pts = [next((r for r in summary if r[factor] == v and r["method"] == method), None) for v in present]
            if not any(pts):
                continue
            means = [p[key] if p else np.nan for p in pts]
            sds = [p.get(f"{key}_sd", 0) if p else 0 for p in pts]
            ax.errorbar(x, means, yerr=sds, fmt="o-", ms=4, capsize=3, color=COLORS[method], label=NAMES[method])
        ax.set_title(METRICS[key])
        if key not in ("apfd", "auroc"):
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.set(xticks=x, xticklabels=[str(v) for v in present], xlabel=xlabel)
        ax.grid(alpha=.2)
    axes[-1].legend(fontsize=7)
    fig.suptitle(title)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def markdown_table(summary, factor, keys=("flip_rate", "recall_at_5pct", "apfd", "auroc"), methods=None):
    methods = methods or [m for m in METHODS if m != "incoming_similarity"]
    lines = [f"| {factor} | method | " + " | ".join(METRICS.get(k, "Flip rate") for k in keys) + " |",
             "|---|---|" + "---|" * len(keys)]
    for r in summary:
        if r["method"] not in methods:
            continue
        cells = []
        for k in keys:
            v, sd = r.get(k), r.get(f"{k}_sd")
            if v is None:
                cells.append("")
            elif k in ("apfd", "auroc"):
                cells.append(f"{v:.3f}" + (f" ± {sd:.3f}" if sd is not None else ""))
            else:
                cells.append(f"{v:.1%}" + (f" ± {sd:.1%}" if sd is not None else ""))
        lines.append(f"| {r[factor]} | {r['name']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
