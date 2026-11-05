"""Pure-Numpy budget sensitivity and CWE-level regression diagnostics."""
from __future__ import annotations

from collections import Counter

import numpy as np


BUDGETS = (1, 2, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100)


def rank_order(scores):
    score = np.asarray(scores, dtype=float)
    if score.ndim != 1 or not np.isfinite(score).all():
        raise ValueError("Risk scores must be finite 1-D arrays")
    return np.argsort(-score, kind="stable")


def recall_at_budget(flips, order, percent):
    y = np.asarray(flips, dtype=bool)
    order = np.asarray(order, dtype=int)
    if len(y) != len(order) or not np.array_equal(np.sort(order), np.arange(len(y))):
        raise ValueError("Order must be a permutation of the flip array")
    total = int(y.sum())
    if total == 0:
        raise ValueError("No flips present")
    if not 0 < percent <= 100:
        raise ValueError("Budget must be in (0,100]")
    k = max(1, int(np.ceil(len(y) * percent / 100)))
    found = int(y[order[:k]].sum())
    return {"budget_pct": float(percent), "tests_run": k, "flips_found": found,
            "recall": found / total, "precision": found / k}


def find_budget_advantage_regions(flips, order_a, order_b, *, step=1):
    """Describe runs of percentage-point budgets where A beats, ties, or loses to B.

    Evaluate each integer percentage from 1 through 100 by default.
    Exact crossover positions *between* these sampled points are unknown.
    """
    if not 0 < step <= 100:
        raise ValueError("step must lie in (0,100]")
    values = list(range(1, 101, step))
    if values[-1] != 100:
        values.append(100)
    regions = []
    for pct in values:
        a = recall_at_budget(flips, order_a, pct)["flips_found"]
        b = recall_at_budget(flips, order_b, pct)["flips_found"]
        relation = "RCM ahead" if a > b else "Softmax ahead" if a < b else "Tie"
        if regions and regions[-1]["relation"] == relation:
            regions[-1]["end_budget_pct"] = pct
        else:
            regions.append({"start_budget_pct": pct, "end_budget_pct": pct,
                            "relation": relation})
    return regions


def per_class_diagnostics(rows, rankings, label_names, *, budget_pct=10):
    """Per-CWE negative flip concentration and discovery at global test budget.

    Input rows must be eligible, previously correct old-class test cases only.
    'Recall@10%' for each CWE is relative to *that CWE's flips*, while
    test selection is performed globally, not within each CWE.
    """
    labels = np.asarray([int(row["true_label"]) for row in rows], dtype=int)
    flips = np.asarray([int(row["negative_flip"]) == 1 for row in rows])
    rcm = np.asarray([float(row["rcm"]) for row in rows])
    if not len(rows):
        raise ValueError("Expected nonempty eligible rows")
    n = len(rows)
    k = max(1, int(np.ceil(n * budget_pct / 100)))
    selected = {}
    for method, order in rankings.items():
        if len(order) != n:
            raise ValueError("Ranking size mismatch")
        flag = np.zeros(n, dtype=bool)
        flag[order[:k]] = True
        selected[method] = flag
    result = []
    for cid, cwe in sorted(label_names.items()):
        mask = labels == int(cid)
        lost = mask & flips
        eligible = int(mask.sum())
        count = int(lost.sum())
        row = {
            "class_id": int(cid), "cwe_id": cwe, "originally_correct": eligible,
            "negative_flips": count,
            "conditional_flip_rate": count / eligible if eligible else None,
            "share_of_all_flips": count / int(flips.sum()) if flips.any() else None,
            "mean_rcm": float(rcm[mask].mean()) if eligible else None,
            "mean_rcm_flipped": float(rcm[lost].mean()) if count else None,
        }
        for method, flag in selected.items():
            prefix = method.lower().replace(" ", "_")
            discovered = int((lost & flag).sum())
            row[f"{prefix}_flips_found_at_{budget_pct}pct"] = discovered
            row[f"{prefix}_class_flip_recall_at_{budget_pct}pct"] = discovered / count if count else None
            row[f"{prefix}_selected_tests_at_{budget_pct}pct"] = int((mask & flag).sum())
        result.append(row)
    return result


def destination_summary(rows, old_count):
    """Summarize destinations, not causes, for observed negative flips."""
    all_flips = [r for r in rows if int(r["negative_flip"]) == 1]
    incoming = [r for r in all_flips if int(r["updated_prediction"]) >= old_count]
    count = Counter(int(r["updated_prediction"]) for r in incoming)
    return {
        "all_flips": len(all_flips), "flips_into_incoming": len(incoming),
        "flips_into_other_old": len(all_flips) - len(incoming),
        "most_common_incoming_destinations": [
            {"class_id": int(label), "flip_count": int(total)}
            for label, total in count.most_common(10)
        ],
    }
