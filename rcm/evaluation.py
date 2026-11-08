"""Regression-test prioritization metrics using pre-update scores only.

The eligible population is all held-out OLD test examples that the old model
classified correctly. A negative flip is old_correct AND updated != true.
No RCM thresholds are fitted using the evaluated outcomes.
"""
from __future__ import annotations

import numpy as np


def ranking_metrics(labels, scores, *, top_fractions=(0.05, 0.1, 0.2, 0.5)):
    """Metrics for a fixed test ranking (larger score = higher risk).

    AUROC is pairwise ranking probability (ties awarded half credit).
    AP is mean precision at positive ranks, after deterministic stable sort.
    Discovery AUC is the trapezoidal area under cumulative recall vs fraction
    of tests run, normalized to [0,1]. This is NOT traditional fault-level APFD.
    """
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=float)
    if y.ndim != 1 or s.shape != y.shape or not len(y):
        raise ValueError("Aligned, non-empty 1D labels and scores required")
    if not np.all(np.isfinite(s)):
        raise ValueError("All risk scores must be finite")
    n = len(y)
    p = int(y.sum())
    neg = n - p
    if p == 0:
        raise ValueError("No negative flips in eligible population; ranking is undefined")
    order = np.argsort(-s, kind="stable")
    ordered = y[order].astype(int)
    cumulative = np.cumsum(ordered)
    ranks = np.arange(1, n + 1)
    ap = float(np.mean(cumulative[ordered == 1] / ranks[ordered == 1]))
    # Average ranks account for tied risk scores, as required by AUROC.
    sorted_idx = np.argsort(s, kind="stable")
    sorted_values = s[sorted_idx]
    midrank = np.empty(n, dtype=float)
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_values[end] == sorted_values[start]:
            end += 1
        midrank[sorted_idx[start:end]] = (start + 1 + end) / 2
        start = end
    auroc = float((midrank[y].sum() - p * (p + 1) / 2) / (p * neg)) if neg else None
    curve = np.concatenate([[0.0], cumulative / p])
    discovery_auc = float(np.trapezoid(curve, dx=1 / n))
    target = int(np.ceil(0.8 * p))
    budget80 = int(np.searchsorted(cumulative, target, side="left") + 1)
    output = {
        "eligible_tests": n,
        "negative_flips": p,
        "flip_prevalence": p / n,
        "auroc": auroc,
        "average_precision": ap,
        "discovery_auc": discovery_auc,
        "tests_for_80pct_flip_recall": budget80,
        "budget_for_80pct_flip_recall": budget80 / n,
    }
    for frac in top_fractions:
        if not 0 < frac <= 1:
            raise ValueError("top fractions must be in (0,1]")
        k = max(1, int(np.ceil(n * frac)))
        found = int(cumulative[k - 1])
        tag = str(int(round(frac * 100)))
        output[f"recall_at_{tag}pct"] = found / p
        output[f"precision_at_{tag}pct"] = found / k
        output[f"flips_found_at_{tag}pct"] = found
    return output


def class_flip_report(true_labels, old_correct, negative_flip, label_to_name):
    y = np.asarray(true_labels)
    correct = np.asarray(old_correct, dtype=bool)
    flips = np.asarray(negative_flip, dtype=bool)
    if not (len(y) == len(correct) == len(flips)):
        raise ValueError("Mismatched array lengths")
    rows = []
    for class_id, name in sorted(label_to_name.items()):
        mask = y == class_id
        eligible = int(np.sum(mask & correct))
        count = int(np.sum(mask & flips))
        rows.append({
            "class_id": int(class_id),
            "cwe_id": name,
            "old_test_count": int(np.sum(mask)),
            "originally_correct_count": eligible,
            "negative_flips": count,
            "conditional_flip_rate": count / eligible if eligible else None,
        })
    return rows
