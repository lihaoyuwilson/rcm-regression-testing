"""The risk rankings compared in every experiment, with one name each.

All rankings are frozen before the update: they use only the old model (V0)
and the incoming classes' training data.

Similarities are cosine similarities of V0's [CLS] embedding to class centroids:
  A = closest incoming-class centroid   B = the test's own class centroid
  C = closest other old-class centroid
"""
from __future__ import annotations

import numpy as np

# id -> (display name, definition). Order is the order in every table and figure.
METHODS = {
    "rcm": ("RCM", "A - B: pull toward a new class relative to the test's own class"),
    "rcm_extended": ("Extended RCM", "max(A - B, C - B): pull toward a new class or another old class"),
    "softmax_margin": ("Softmax margin", "1 - (p1 - p2) of V0's softmax"),
    "hybrid_rcm_softmax": ("Hybrid: RCM + Softmax",
                           "start with RCM's top test, then alternate unique picks from RCM and Softmax margin"),
    "hybrid_extended_softmax": ("Hybrid: Extended RCM + Softmax",
                                "the same alternation with Extended RCM"),
    "incoming_similarity": ("Incoming similarity", "A alone"),
    "random": ("Random", "uniform random order (fixed seed)"),
}
NAMES = {key: name for key, (name, _) in METHODS.items()}
RANDOM_SEED = 3407


def stable_order(scores, ids):
    """Indices from highest to lowest score; ties broken by ascending CVE ID."""
    scores = np.asarray(scores, dtype=float)
    ids = np.asarray(ids, dtype=str)
    if scores.shape != ids.shape or not np.isfinite(scores).all():
        raise ValueError("Aligned, finite scores and IDs required")
    return np.lexsort((ids, -scores))


def alternate(first, second):
    """Interleave two full rankings, starting with `first`, skipping repeats."""
    lists, positions, seen, merged, turn = (list(first), list(second)), [0, 0], set(), [], 0
    while len(merged) < len(lists[0]):
        order = lists[turn]
        while positions[turn] < len(order):
            item = order[positions[turn]]
            positions[turn] += 1
            if item not in seen:
                seen.add(item)
                merged.append(item)
                break
        turn = 1 - turn
    return np.asarray(merged, dtype=int)


def order_to_scores(order):
    """Scores that reproduce a full ranking (best first)."""
    scores = np.empty(len(order), dtype=float)
    scores[np.asarray(order, dtype=int)] = np.arange(len(order), 0, -1, dtype=float)
    return scores


def method_scores(ids, rcm, softmax_margin, incoming_similarity=None, old_margin=None):
    """Return {method id: scores} for the given tests.

    old_margin (C - B) enables Extended RCM and its hybrid; incoming_similarity (A)
    enables the A-only ablation. Scores are aligned with `ids`.
    """
    ids = np.asarray(ids, dtype=str)
    rcm = np.asarray(rcm, dtype=float)
    softmax_margin = np.asarray(softmax_margin, dtype=float)
    soft_order = stable_order(softmax_margin, ids)
    scores = {"rcm": rcm, "softmax_margin": softmax_margin}
    if old_margin is not None:
        scores["rcm_extended"] = np.maximum(rcm, np.asarray(old_margin, dtype=float))
    scores["hybrid_rcm_softmax"] = order_to_scores(alternate(stable_order(rcm, ids), soft_order))
    if old_margin is not None:
        scores["hybrid_extended_softmax"] = order_to_scores(
            alternate(stable_order(scores["rcm_extended"], ids), soft_order))
    if incoming_similarity is not None:
        scores["incoming_similarity"] = np.asarray(incoming_similarity, dtype=float)
    # Random draws are tied to sorted CVE IDs, so the same test gets the same draw in every run.
    draws = dict(zip(sorted(ids), np.random.default_rng(RANDOM_SEED).random(len(ids))))
    scores["random"] = np.array([draws[i] for i in ids])
    return {key: scores[key] for key in METHODS if key in scores}
