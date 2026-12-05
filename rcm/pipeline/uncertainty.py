"""Paired bootstrap confidence intervals for method differences on one run.

The trained models are fixed: the bootstrap resamples the run's eligible test
cases with replacement and scores both methods on the same resample, so the
interval reflects which tests happen to be in the test set, not training
randomness (the seed comparison covers that).

Each method's ranking is computed once on the full test set; a resample keeps
that order (a duplicated test sits next to its copy), which matches the metric
definitions in metrics.py (AUROC there counts exact score ties as half; the
resampled AUROC uses the tie-break order, a negligible difference for continuous
scores). Point estimates come from metrics.py.
"""
from __future__ import annotations

import numpy as np

from .methods import NAMES, stable_order
from .metrics import ranking_metrics

PAIRS = (("hybrid_rcm_softmax", "softmax_margin"), ("rcm", "softmax_margin"),
         ("hybrid_extended_softmax", "softmax_margin"))
KEYS = ("recall_at_5pct", "apfd", "auroc")


def _metrics(y_sorted):
    """Recall@5%, APFD and AUROC of a ranking given the flip labels in ranked order (no ties across labels)."""
    n, m = len(y_sorted), int(y_sorted.sum())
    k = max(1, int(np.ceil(n * 0.05)))
    positions = np.flatnonzero(y_sorted) + 1
    negatives_after = (n - positions) - (m - np.arange(1, m + 1))
    return (y_sorted[:k].sum() / m,
            1 - positions.sum() / (n * m) + 1 / (2 * n),
            negatives_after.sum() / (m * (n - m)))


def paired_bootstrap(run, replicates=1000, seed=3407, pairs=PAIRS):
    """Point difference and 95% percentile interval for each pair and key."""
    flips = np.asarray(run["flips"], dtype=int)
    ids = run["ids"]
    needed = {m for pair in pairs for m in pair if all(p in run["scores"] for p in pair)}
    position = {}
    for method in needed:
        rank = np.empty(len(flips), dtype=np.int64)
        rank[stable_order(run["scores"][method], ids)] = np.arange(len(flips))
        position[method] = rank
    rng = np.random.default_rng(seed)
    samples = {method: [] for method in needed}
    for _ in range(replicates):
        take = rng.integers(0, len(flips), size=len(flips))
        y = flips[take]
        if y.sum() in (0, len(y)):
            continue
        for method in needed:
            samples[method].append(_metrics(y[np.argsort(position[method][take], kind="stable")]))
    full = {method: [ranking_metrics(flips, run["scores"][method], ids)[k] for k in KEYS] for method in needed}
    rows = []
    for a, b in pairs:
        if a not in needed or b not in needed:
            continue
        diff = np.asarray(samples[a]) - np.asarray(samples[b])
        row = {"comparison": f"{NAMES[a]} minus {NAMES[b]}", "replicates": len(diff)}
        for i, key in enumerate(KEYS):
            row[key] = full[a][i] - full[b][i]
            row[f"{key}_ci_lower"], row[f"{key}_ci_upper"] = np.quantile(diff[:, i], [0.025, 0.975])
            row[f"{key}_excludes_zero"] = bool(row[f"{key}_ci_lower"] > 0 or row[f"{key}_ci_upper"] < 0)
        rows.append(row)
    return rows
