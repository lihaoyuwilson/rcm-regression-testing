"""Evaluation-only CWE exclusions and paired bootstrap comparisons.

No model retraining, embedding recomputation, or test-outcome-based score tuning.
"""
from __future__ import annotations

import numpy as np

from rcm.evaluation import ranking_metrics

METRICS = ("auroc", "average_precision", "recall_at_5pct",
           "recall_at_10pct", "budget_for_80pct_flip_recall")


def evaluate_subset(labels, rcm, softmax):
    """Evaluate both fixed rankings on exactly the same eligible examples."""
    a = ranking_metrics(labels, rcm, top_fractions=(0.05, 0.10))
    b = ranking_metrics(labels, softmax, top_fractions=(0.05, 0.10))
    diffs = {name: a[name] - b[name] if a[name] is not None and b[name] is not None
             else None for name in METRICS}
    return {"rcm": a, "softmax": b, "delta_rcm_minus_softmax": diffs}


def paired_bootstrap(labels, rcm, softmax, *, replicates=500, seed=3407):
    """Row-paired nonparametric bootstrap on a *fixed* model update.

    Both methods receive the same resampled rows. CI captures test-set
    sampling variability, NOT seed/update variability or causal significance.
    The sampling unit is a CVE; near-duplicate CVEs could violate independence.
    """
    y = np.asarray(labels, dtype=bool)
    r = np.asarray(rcm, dtype=float)
    s = np.asarray(softmax, dtype=float)
    if y.ndim != 1 or not (len(y) == len(r) == len(s)):
        raise ValueError("Aligned one-dimensional arrays required")
    if replicates < 1:
        raise ValueError("Require at least one bootstrap replicate")
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("Bootstrap requires both flips and non-flips")
    rng = np.random.default_rng(seed)
    samples = {k: [] for k in METRICS}
    skipped = 0
    n = len(y)
    for _ in range(replicates):
        take = rng.integers(0, n, size=n)
        if not np.any(y[take]) or np.all(y[take]):
            skipped += 1
            continue
        result = evaluate_subset(y[take], r[take], s[take])
        for metric, value in result["delta_rcm_minus_softmax"].items():
            if value is not None:
                samples[metric].append(value)
    intervals = {}
    for metric, values in samples.items():
        intervals[metric] = {
            "ci_lower": float(np.quantile(values, 0.025)) if values else None,
            "ci_upper": float(np.quantile(values, 0.975)) if values else None,
            "bootstrap_mean": float(np.mean(values)) if values else None,
            "replicates_used": len(values),
        }
    return {"intervals": intervals, "replicates_requested": replicates,
            "degenerate_resamples_skipped": skipped, "seed": seed}


def prepare_ablation(rows, label_to_id, excluded_cwes):
    """Filter originally correct OLD-class cases, then exclude named CWEs."""
    unknown = set(excluded_cwes) - set(label_to_id)
    if unknown:
        raise ValueError(f"Unknown CWE labels: {sorted(unknown)}")
    exclude_ids = {int(label_to_id[c]) for c in excluded_cwes}
    subset = [r for r in rows if int(r["old_correct"]) == 1
              and int(r["true_label"]) not in exclude_ids]
    if not subset:
        raise ValueError("No eligible cases after exclusion")
    labels = np.array([int(r["negative_flip"]) == 1 for r in subset])
    rcm = np.array([float(r["rcm"]) for r in subset])
    softmax = np.array([float(r["softmax_margin_risk"]) for r in subset])
    if len(subset) != len({r["cve_id"] for r in subset}):
        raise ValueError("Duplicate CVE IDs")
    return labels, rcm, softmax
