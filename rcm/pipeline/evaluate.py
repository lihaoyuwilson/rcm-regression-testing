"""Evaluate every finished run with the same methods and metrics.

For each run: read old_test_regressions.csv, check the saved flips against the
predictions, build every method's ranking on the tests V0 got right, and
compute the metrics. Results go to <run>/rankings.csv and are returned.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from rcm.scoring import negative_flip_labels

from .config import plan
from .methods import METHODS, NAMES, method_scores
from .metrics import ranking_metrics


def _read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def old_margin_lookup(cfg):
    """C - B for every old test from the frozen V0 (same for all runs: it ignores incoming classes)."""
    base = Path(cfg["outputs"]) / f"preupdate_seed{cfg['v0']['seed']}"
    for path in (base / "preupdate_scores.csv", base / "old_margin_scores.csv"):
        if path.is_file():
            rows = _read_csv(path)
            if rows and "old_margin" in rows[0]:
                return {r["cve_id"]: float(r["old_margin"]) for r in rows}
    return None


def load_run(directory, old_margin=None):
    """Flip labels and every method's scores for one run, on V0-correct tests."""
    rows = _read_csv(Path(directory) / "old_test_regressions.csv")
    ids = [r["cve_id"] for r in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"{directory}: expected unique CVE IDs")
    y, old, new, saved_correct, saved_flips = (np.array([int(r[k]) for r in rows]) for k in (
        "true_label", "old_prediction", "updated_prediction", "old_correct", "negative_flip"))
    eligible = y == old
    flips = negative_flip_labels(y, old, new)
    if not np.array_equal(eligible, saved_correct) or not np.array_equal(flips, saved_flips):
        raise ValueError(f"{directory}: saved correctness or flips disagree with the predictions")
    keep = [r for r, e in zip(rows, eligible) if e]
    keep_ids = [r["cve_id"] for r in keep]
    if "old_margin" in rows[0]:
        margin = [float(r["old_margin"]) for r in keep]
    elif old_margin is not None and all(i in old_margin for i in keep_ids):
        margin = [old_margin[i] for i in keep_ids]
    else:
        margin = None
    scores = method_scores(keep_ids, [float(r["rcm"]) for r in keep],
                           [float(r["softmax_margin_risk"]) for r in keep],
                           [float(r["incoming_similarity"]) for r in keep], margin)
    cohort = tuple(sorted((r["cve_id"], r["true_label"], r["old_prediction"]) for r in rows))
    return dict(ids=keep_ids, flips=flips[eligible].astype(int), scores=scores, rows=rows, cohort=cohort,
                flips_all=flips, eligible=eligible)


def evaluate_run(directory, old_margin=None):
    run = load_run(directory, old_margin)
    metrics = {method: ranking_metrics(run["flips"], s, run["ids"]) for method, s in run["scores"].items()}
    out = Path(directory) / "rankings.csv"
    fields = ["method", "name", *next(iter(metrics.values())).keys()]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for method, m in metrics.items():
            writer.writerow({"method": method, "name": NAMES[method], **m})
    return {"metrics": metrics, "cohort": run["cohort"], "run": run}


def evaluate_all(cfg):
    """Evaluate every finished planned run; check they all share one test cohort."""
    margin = old_margin_lookup(cfg)
    results, cohorts = {}, set()
    for run in plan(cfg):
        if not run.done:
            print(f"not finished: {run.directory}")
            continue
        result = evaluate_run(run.directory, margin)
        cohorts.add(result["cohort"])
        results[run.directory] = (run, result)
        m = result["metrics"]
        print(f"{str(run.directory):<44} flips {m['rcm']['negative_flips']:>5}  "
              f"R@5% RCM {m['rcm']['recall_at_5pct']:.3f}  Softmax {m['softmax_margin']['recall_at_5pct']:.3f}")
    if len(cohorts) > 1:
        raise ValueError("Runs do not share one old-class test set and V0 predictions")
    if any("rcm_extended" not in r["metrics"] for _, r in results.values()):
        print("Some runs have no old-margin scores yet: Extended RCM and its hybrid are skipped (run the `scores` stage).")
    return results


__all__ = ["METHODS", "evaluate_all", "evaluate_run", "load_run", "old_margin_lookup"]
