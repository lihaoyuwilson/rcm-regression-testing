"""Robustness: does the ranking comparison hold across every run?

Pairs methods within each run (same tests, same flips) and summarizes the
differences over all finished runs: the update seeds, replay fractions,
incoming-class counts and training strategies. Hybrid: RCM + Softmax is the
primary method, compared with Softmax margin and with RCM alone; Hybrid:
Extended RCM + Softmax is compared with the primary hybrid.
"""
from __future__ import annotations

from pathlib import Path
from statistics import mean, median

from .methods import NAMES
from .tables import write_csv

PAIRS = [("hybrid_rcm_softmax", "softmax_margin"), ("hybrid_rcm_softmax", "rcm"),
         ("rcm", "softmax_margin"), ("hybrid_extended_softmax", "hybrid_rcm_softmax"),
         ("rcm_extended", "rcm")]
KEYS = ("recall_at_1pct", "recall_at_5pct", "recall_at_10pct", "recall_at_20pct", "apfd", "auroc")


def describe(run):
    return (f"seed {run.seed}, {run.incoming} new classes, {100 * run.replay_fraction:g}% replay, "
            f"{run.strategy.replace('_', ' ')}")


def run(cfg, results):
    out = Path(cfg["results"]) / "rq3" / "robustness"
    per_run, summary = [], []
    for a, b in PAIRS:
        for run_spec, result in results.values():
            m = result["metrics"]
            if a in m and b in m:
                per_run.append({"comparison": f"{NAMES[a]} minus {NAMES[b]}", "run": describe(run_spec),
                                **{k: m[a][k] - m[b][k] for k in KEYS}})
        rows = [r for r in per_run if r["comparison"] == f"{NAMES[a]} minus {NAMES[b]}"]
        if not rows:
            continue
        row = {"comparison": rows[0]["comparison"], "runs": len(rows)}
        for k in KEYS:
            values = [r[k] for r in rows]
            row[f"{k}_mean"] = mean(values)
            row[f"{k}_median"] = median(values)
            row[f"{k}_wins"] = sum(v > 0 for v in values)
        summary.append(row)
    write_csv(out / "paired_differences.csv", per_run)
    write_csv(out / "summary.csv", summary)
    lines = ["## Robustness: method differences across all runs", "",
             f"Paired differences on each of the {len(results)} runs (seeds 0/21/42 and every seed-42 condition); wins = runs where the first method is better.", "",
             "| Comparison | Runs | Recall@5% diff (mean) | wins | APFD diff (mean) | wins | AUROC diff (mean) | wins |",
             "|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['comparison']} | {r['runs']} | {r['recall_at_5pct_mean']:+.1%} | {r['recall_at_5pct_wins']} "
                     f"| {r['apfd_mean']:+.3f} | {r['apfd_wins']} | {r['auroc_mean']:+.3f} | {r['auroc_wins']} |")
    (out / "README.md").write_text("\n".join(lines) + "\n")
    return lines
