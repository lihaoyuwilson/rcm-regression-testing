"""RCM, RCM3, Softmax and the two RCM + Softmax hybrids on every seed-42 run.

Needs outputs/preupdate_seed42/old_margin_scores.csv for RCM3 and RCM3 + Softmax
(python -m scripts.evaluate --stage old-margin); without it only the original
hybrid is added. Writes outputs/hybrid_seed42/hybrid_rankings.csv.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from rcm.hybrid_rankings import DEFAULT_OLD_MARGIN, load_old_margin
from rcm.workflows.rq3_compare import evaluate_run
from rcm.workflows.rq3_runs import (
    REPLAY_FRACTIONS, STRATEGIES, SUBSET_SEED, incoming_update_dir, replay_dir, strategy_dir,
)

SEED = 42
BUDGETS = (1, 5, 10, 20, 50)


def seed42_runs(outputs=Path("outputs")):
    runs = [("core: 22 classes, 5% replay", replay_dir(SEED, "0.05", outputs))]
    runs += [(f"replay {100 * float(f):g}%", replay_dir(SEED, f, outputs))
             for f in REPLAY_FRACTIONS if float(f) != 0.05]
    candidates = sorted(outputs.glob(f"incoming_*_subsetseed{SUBSET_SEED}_*"),
                        key=lambda p: (int(p.name.split("_")[1]), int(p.name.rsplit("_", 1)[1])))
    runs += [(f"incoming {p.name.split('_')[1]} classes", incoming_update_dir(p, SEED)) for p in candidates]
    runs += [(s.replace("_", " "), strategy_dir(SEED, s, outputs)) for s in STRATEGIES if s != "replay_continuation"]
    return runs


def ranking_rows(run, label):
    """Per-method metrics, including Ariful's APFD, from the scores evaluate_run used."""
    rows = []
    for method, metrics in run["rankings"].items():
        rows.append({"run": label, "method": method, "eligible_tests": run["eligible_tests"],
                     "negative_flips": run["negative_flips"], "flip_rate": run["flip_rate"],
                     "apfd": run["apfd"].get(method),
                     **{f"recall_at_{b}pct": metrics.get(f"recall_at_{b}pct") for b in BUDGETS},
                     "auroc": metrics["auroc"], "average_precision": metrics["average_precision"],
                     "budget_for_80pct_flip_recall": metrics["budget_for_80pct_flip_recall"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-margin", type=Path, default=DEFAULT_OLD_MARGIN)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/hybrid_seed42"))
    args = parser.parse_args()
    margin = load_old_margin(args.old_margin)
    if margin is None:
        print(f"{args.old_margin} not found: RCM3 and RCM3 + Softmax are skipped.")
    rows = []
    for label, path in seed42_runs():
        if not (path / "summary.json").is_file():
            print(f"Missing: {path}")
            continue
        run = evaluate_run(path, old_margin=margin)
        rows += ranking_rows(run, label)
    if not rows:
        parser.error("No completed seed-42 runs found.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / "hybrid_rankings.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'run':<32} {'method':<16} {'R@5%':>7} {'R@10%':>7} {'APFD':>7} {'AUROC':>7}")
    for r in rows:
        print(f"{r['run']:<32} {r['method']:<16} {r['recall_at_5pct']:>7.1%} {r['recall_at_10pct']:>7.1%} "
              f"{r['apfd']:>7.3f} {r['auroc']:>7.3f}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
