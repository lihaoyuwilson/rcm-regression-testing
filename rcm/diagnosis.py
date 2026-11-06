"""Pure evaluation helpers for RQ2: destination hypotheses and class risk."""
from __future__ import annotations

import numpy as np


def topk_incoming(z, centroids, incoming_ids, k=3):
    """Rank incoming centroids by cosine similarity, independent of the update."""
    z = np.asarray(z, dtype=np.float64)
    c = np.asarray(centroids, dtype=np.float64)
    ids = np.asarray(incoming_ids, dtype=int)
    if z.ndim != 2 or c.ndim != 2 or z.shape[1] != c.shape[1]:
        raise ValueError("Expected aligned 2D embeddings and centroids")
    if len(ids) != len(c) or not 1 <= k <= len(ids):
        raise ValueError("Invalid incoming IDs or k")
    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(c)):
        raise ValueError("Nonfinite embedding")
    zn = np.linalg.norm(z, axis=1, keepdims=True)
    cn = np.linalg.norm(c, axis=1, keepdims=True)
    if np.any(zn == 0) or np.any(cn == 0):
        raise ValueError("Zero-norm embedding")
    sims = (z / zn) @ (c / cn).T
    order = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    return ids[order]


def destination_metrics(destination, predicted_topk, old_count, prior_order):
    """Evaluate only negative flips whose updated destination is an incoming CWE."""
    dest = np.asarray(destination, dtype=int)
    top = np.asarray(predicted_topk, dtype=int)
    priors = np.asarray(prior_order, dtype=int)
    if top.ndim != 2 or len(top) != len(dest) or len(priors) < top.shape[1]:
        raise ValueError("Destination, top-k and prior-order lengths mismatch")
    if not len(dest):
        raise ValueError("No eligible destination cases")
    if np.any(dest < old_count):
        raise ValueError("Only incoming-class destination cases are valid here")
    top1 = top[:, 0] == dest
    topk = np.any(top == dest[:, None], axis=1)
    return {
        "n_incoming_destination_flips": int(len(dest)),
        "rcm_top1_matches": int(top1.sum()),
        "rcm_top1_accuracy": float(top1.mean()),
        "rcm_topk_matches": int(topk.sum()),
        "rcm_topk_accuracy": float(topk.mean()),
        "k": int(top.shape[1]),
        "training_frequency_top1_accuracy": float(np.mean(dest == priors[0])),
        "training_frequency_topk_accuracy": float(np.mean(np.isin(dest, priors[:top.shape[1]]))),
        "uniform_random_expected_top1": 1 / len(priors),
        "uniform_random_expected_topk": top.shape[1] / len(priors),
        "warning": "Destination agreement is not evidence of causal attribution.",
    }


def class_risk_association(labels, old_correct, flips, risk, old_ids):
    """Compare pre-update class mean RCM with observed conditional flip rate."""
    from scipy.stats import kendalltau, spearmanr
    y = np.asarray(labels, dtype=int)
    correct = np.asarray(old_correct, dtype=bool)
    flip = np.asarray(flips, dtype=bool)
    score = np.asarray(risk, dtype=float)
    rows = []
    for cid in old_ids:
        eligible = (y == cid) & correct
        n = int(eligible.sum())
        if not n:
            continue
        rows.append({
            "class_id": int(cid), "eligible": n,
            "mean_rcm": float(score[eligible].mean()),
            "flip_rate": float(flip[eligible].mean()),
            "flips": int(flip[eligible].sum()),
        })
    if len(rows) < 3:
        raise ValueError("Need at least three represented old classes")
    a = [r["mean_rcm"] for r in rows]
    b = [r["flip_rate"] for r in rows]
    sp = spearmanr(a, b)
    kt = kendalltau(a, b)
    return rows, {
        "n_old_classes": len(rows),
        "spearman_rho": float(sp.statistic),
        "spearman_pvalue": float(sp.pvalue),
        "kendall_tau": float(kt.statistic),
        "kendall_pvalue": float(kt.pvalue),
        "note": "Exploratory 25-class association, not an independent-update validation.",
    }
