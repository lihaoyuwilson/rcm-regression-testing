"""Compute Relative Centroid Margin (RCM) without retraining any model.

Embeddings must all be extracted using the same *old* frozen encoder.
Centroids must be computed from TRAINING examples (never held-out tests).
"""
from __future__ import annotations

import numpy as np


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if not np.all(np.isfinite(v)):
        raise ValueError("Embeddings must be finite")
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("Zero-norm embedding or centroid")
    return v / norms


def score_rcm(
    test_embeddings: np.ndarray,
    true_old_labels: np.ndarray,
    old_centroids: np.ndarray,
    old_class_ids: np.ndarray,
    incoming_centroids: np.ndarray,
    incoming_class_ids: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return RCM = max_new cosine(z, mu_new) - cosine(z, mu_true_old).

    Rows in centroid matrices correspond to class IDs in their ID arrays.
    Assumes old-test examples have known ground-truth labels. In experimental
    prediction, filter to samples correctly classified by the old model.
    """
    z = np.asarray(test_embeddings, dtype=np.float64)
    old_c = np.asarray(old_centroids, dtype=np.float64)
    new_c = np.asarray(incoming_centroids, dtype=np.float64)
    labels = np.asarray(true_old_labels)
    old_ids = np.asarray(old_class_ids)
    new_ids = np.asarray(incoming_class_ids)
    if z.ndim != 2 or old_c.ndim != 2 or new_c.ndim != 2:
        raise ValueError("Embeddings and centroid matrices must be 2D")
    if not (z.shape[1] == old_c.shape[1] == new_c.shape[1]):
        raise ValueError("Embedding dimensions must agree")
    if len(z) != len(labels) or len(old_c) != len(old_ids) or len(new_c) != len(new_ids):
        raise ValueError("Row and label counts must agree")
    if len(old_ids) == 0 or len(new_ids) == 0:
        raise ValueError("At least one old and incoming class is required")
    if len(set(old_ids.tolist())) != len(old_ids) or len(set(new_ids.tolist())) != len(new_ids):
        raise ValueError("Class IDs must be unique")
    id_to_row = {label: idx for idx, label in enumerate(old_ids.tolist())}
    try:
        own_rows = np.array([id_to_row[label] for label in labels.tolist()])
    except KeyError as exc:
        raise ValueError(f"Missing old class centroid for label {exc.args[0]}") from exc
    z = _normalize(z)
    old_c = _normalize(old_c)
    new_c = _normalize(new_c)
    similarities = z @ new_c.T
    closest_rows = np.argmax(similarities, axis=1)
    a = similarities[np.arange(len(z)), closest_rows]
    b = np.sum(z * old_c[own_rows], axis=1)
    return {
        "rcm": a - b,
        "incoming_similarity": a,
        "own_similarity": b,
        "predicted_culprit": new_ids[closest_rows],
    }


def negative_flip_labels(
    true_labels: np.ndarray,
    old_predictions: np.ndarray,
    new_predictions: np.ndarray,
) -> np.ndarray:
    """True exactly when a previously correct prediction becomes incorrect."""
    y, old, new = map(np.asarray, (true_labels, old_predictions, new_predictions))
    if y.ndim != 1 or old.shape != y.shape or new.shape != y.shape:
        raise ValueError("All prediction and label arrays must be aligned 1D vectors")
    return (old == y) & (new != y)
