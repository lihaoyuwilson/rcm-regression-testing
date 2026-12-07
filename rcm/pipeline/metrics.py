"""One set of ranking metrics for every experiment.

Each ranking is ordered by descending score with ascending CVE ID breaking
ties, and evaluated on the tests V0 classified correctly (the only tests that
can show a negative flip).
"""
from __future__ import annotations

import numpy as np

from .methods import stable_order

BUDGETS = (1, 5, 10, 20, 50)
METRICS = {
    "recall_at_1pct": "Recall at 1% budget",
    "recall_at_5pct": "Recall at 5% budget",
    "recall_at_10pct": "Recall at 10% budget",
    "recall_at_20pct": "Recall at 20% budget",
    "recall_at_50pct": "Recall at 50% budget",
    "apfd": "APFD",
    "auroc": "AUROC",
    "average_precision": "Average precision",
    "budget_for_80pct_recall": "Budget for 80% recall",
}


def ranking_metrics(flips, scores, ids, budgets=BUDGETS):
    """Metrics of one ranking. flips: 1 if the test flipped after the update."""
    y = np.asarray(flips, dtype=int)
    s = np.asarray(scores, dtype=float)
    if y.ndim != 1 or y.shape != s.shape or not len(y):
        raise ValueError("Aligned, non-empty flips and scores required")
    n, m = len(y), int(y.sum())
    if m == 0:
        raise ValueError("No negative flips: rankings are undefined")
    ranked = y[stable_order(s, ids)]
    cumulative = np.cumsum(ranked)
    positions = np.flatnonzero(ranked == 1) + 1
    result = {f"recall_at_{b}pct": float(cumulative[max(1, int(np.ceil(n * b / 100))) - 1] / m)
              for b in budgets}
    result["apfd"] = float(1 - positions.sum() / (n * m) + 1 / (2 * n))
    # AUROC with tied scores counted as half, independent of the tie-break.
    order = np.argsort(s, kind="stable")
    sorted_scores = s[order]
    ranks = np.empty(n, dtype=float)
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    negatives = n - m
    result["auroc"] = float((ranks[y == 1].sum() - m * (m + 1) / 2) / (m * negatives)) if negatives else None
    result["average_precision"] = float(np.mean(np.arange(1, m + 1) / positions))
    target = int(np.ceil(0.8 * m))
    result["tests_for_80pct_recall"] = int(positions[target - 1])
    result["budget_for_80pct_recall"] = float(positions[target - 1] / n)
    result.update(eligible_tests=n, negative_flips=m, flip_rate=m / n)
    return result
