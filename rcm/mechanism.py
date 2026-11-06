"""Experiment 4: evaluation-only diagnostics of RCM and regression pathways.

All rankings use PRE-update scores. Outcome labels are used only to evaluate
the rankings and describe observations, not to tune or change RCM.
"""
from __future__ import annotations

import numpy as np

from rcm.evaluation import ranking_metrics

BUDGETS = (0.01, 0.05, 0.10, 0.20)
METHODS = {
    "RCM": "rcm",
    "Incoming A": "incoming_similarity",
    "Own distance -B": "own_similarity",
    "Softmax": "softmax_margin_risk",
}


def parse_eligible(rows, old_count):
    """Check row consistency and return aligned, previously correct old tests."""
    if old_count < 1:
        raise ValueError("old_count must be positive")
    if not rows or len({r["cve_id"] for r in rows}) != len(rows):
        raise ValueError("Empty data or duplicate CVE IDs")
    clean = []
    for r in rows:
        truth = int(r["true_label"])
        old_pred = int(r["old_prediction"])
        new_pred = int(r["updated_prediction"])
        correct = int(r["old_correct"])
        flip = int(r["negative_flip"])
        if truth < 0 or truth >= old_count:
            raise ValueError("Expected only old-class test rows")
        if correct != int(old_pred == truth):
            raise ValueError(f"Inconsistent old correctness for {r['cve_id']}")
        if flip != int(correct == 1 and new_pred != truth):
            raise ValueError(f"Inconsistent negative flip for {r['cve_id']}")
        if correct:
            clean.append(r)
    if not clean:
        raise ValueError("No originally correct old tests")
    return clean


def score_arrays(rows):
    values = {}
    for name, key in METHODS.items():
        values[name] = np.array([
            -float(r[key]) if name == "Own distance -B" else float(r[key])
            for r in rows
        ], dtype=float)
        if not np.isfinite(values[name]).all():
            raise ValueError(f"Nonfinite scores: {name}")
    if not np.allclose(values["RCM"], values["Incoming A"] + values["Own distance -B"],
                       rtol=1e-4, atol=1e-5):
        raise ValueError("Stored RCM does not match A minus B")
    return values


def flip_masks(rows, old_count):
    flipped = np.array([bool(int(r["negative_flip"])) for r in rows])
    dest = np.array([int(r["updated_prediction"]) for r in rows])
    return {
        "all_flips": flipped,
        "old_to_incoming": flipped & (dest >= old_count),
        "old_to_old": flipped & (dest < old_count),
    }


def metrics_by_type(masks, scores):
    """Each subtype is a positive-vs-unchanged comparison.

    All other flip subtypes are excluded, rather than treated as negatives.
    The eligible cohort and negative set then agree across subtype evaluations.
    """
    all_flips = masks["all_flips"]
    result = {}
    for kind, positive in masks.items():
        population = np.ones(len(all_flips), dtype=bool) if kind == "all_flips" else (
            (~all_flips) | positive
        )
        n_pos = int(positive.sum())
        n_neg = int((population & ~all_flips).sum())
        if not n_pos or not n_neg:
            result[kind] = {"positives": n_pos, "unchanged": n_neg,
                            "metrics": None, "note": "Not enough positive and negative cases"}
            continue
        result[kind] = {
            "positives": n_pos, "unchanged": n_neg,
            "metrics": {
                name: ranking_metrics(positive[population], score[population],
                                      top_fractions=BUDGETS)
                for name, score in scores.items()
            },
            "note": "Subtype vs unchanged; competing flip type excluded",
        }
    return result


def subtype_discovery_at_global_budget(masks, scores, budgets=BUDGETS):
    """At global budget k, count discoveries of BOTH subtypes in one ranking.

    Avoids misinterpreting subtype-specific AUROC/AP as the operational budget.
    """
    n = len(masks["all_flips"])
    report = []
    for method, score in scores.items():
        order = np.argsort(-score, kind="stable")
        for budget in budgets:
            k = max(1, int(np.ceil(n * budget)))
            selected = order[:k]
            entry = {"method": method, "budget_pct": budget * 100, "tests_run": k}
            for kind, label in masks.items():
                found = int(label[selected].sum())
                total = int(label.sum())
                entry[kind + "_found"] = found
                entry[kind + "_recall"] = found / total if total else None
            report.append(entry)
    return report


def summarize_score_distributions(masks, scores):
    """Descriptive score means/quantiles; no post-hoc score selection."""
    groups = {
        "unchanged": ~masks["all_flips"],
        "old_to_incoming": masks["old_to_incoming"],
        "old_to_old": masks["old_to_old"],
    }
    result = []
    for group, mask in groups.items():
        for method, values in scores.items():
            v = values[mask]
            result.append({
                "group": group, "method": method, "count": int(v.size),
                "mean": float(v.mean()) if v.size else None,
                "median": float(np.median(v)) if v.size else None,
                "p10": float(np.quantile(v, .1)) if v.size else None,
                "p90": float(np.quantile(v, .9)) if v.size else None,
            })
    return result


def missed_examples(rows, masks, scores, *, budgets=BUDGETS, focus_cwes=None):
    """Examples the RCM global Top-10% misses, with all score ranks.

    These are descriptive cases, not supervised training examples.
    """
    n = len(rows)
    order = {name: np.argsort(-v, kind="stable") for name, v in scores.items()}
    ranks = {}
    for name, idx in order.items():
        rank = np.empty(n, dtype=int)
        rank[idx] = np.arange(1, n + 1)
        ranks[name] = rank
    cutoff = max(1, int(np.ceil(n * .10)))
    output = []
    for i, r in enumerate(rows):
        if not masks["all_flips"][i] or ranks["RCM"][i] <= cutoff:
            continue
        cwe = (focus_cwes or {}).get(int(r["true_label"]), str(r["true_label"]))
        output.append({
            "cve_id": r["cve_id"], "original_cwe": cwe,
            "updated_destination": int(r["updated_prediction"]),
            "regression_type": "old_to_incoming" if masks["old_to_incoming"][i] else "old_to_old",
            "rcm": float(scores["RCM"][i]),
            "incoming_A": float(scores["Incoming A"][i]),
            "own_B": -float(scores["Own distance -B"][i]),
            "softmax_risk": float(scores["Softmax"][i]),
            "rcm_rank": int(ranks["RCM"][i]),
            "softmax_rank": int(ranks["Softmax"][i]),
            "rcm_percentile_from_top": float(ranks["RCM"][i] / n),
            "softmax_percentile_from_top": float(ranks["Softmax"][i] / n),
        })
    # Inspect cases that softmax would have tested earliest.
    return sorted(output, key=lambda r: (r["softmax_rank"], r["rcm_rank"]))
