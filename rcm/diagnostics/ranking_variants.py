"""Frozen, outcome-independent scores and complete CVE test orders."""
from __future__ import annotations

import numpy as np
import pandas as pd

from rcm.experiments.metrics import stable_order
from rcm.scoring import _normalize, score_rcm
from rcm.workflows.score_preupdate import class_centroids

from .artifacts import require

MAIN_METHODS = ("rcm2", "softmax", "rcm3", "rcm2_softmax", "rcm3_softmax")
ABLATIONS = ("old_margin", "incoming_only", "max_competitor_only")
METHODS = MAIN_METHODS + ABLATIONS
FUSIONS = {"rcm2_softmax": "rcm2", "rcm3_softmax": "rcm3"}


def score_components(test_embeddings, labels, old_centroids, old_ids, incoming_centroids, incoming_ids):
    """Compute A, B, C with exact ties resolved by the lowest active label."""
    z, old, new = map(np.asarray, (test_embeddings, old_centroids, incoming_centroids))
    labels, old_ids, incoming_ids = map(np.asarray, (labels, old_ids, incoming_ids))
    require(z.ndim == old.ndim == new.ndim == 2 and z.shape[1] == old.shape[1] == new.shape[1],
            "Embedding and centroid dimensions must agree")
    require(labels.shape == (len(z),) and old_ids.shape == (len(old),) and incoming_ids.shape == (len(new),),
            "Embedding and centroid labels must be aligned vectors")
    require(len(old_ids) >= 2 and len(incoming_ids) >= 1, "At least two old classes and one incoming class required")
    require(len(set(old_ids) | set(incoming_ids)) == len(old_ids) + len(incoming_ids), "Class IDs must be unique and disjoint")
    old_order, new_order = np.argsort(old_ids), np.argsort(incoming_ids)
    old, old_ids = old[old_order], old_ids[old_order]
    new, incoming_ids = new[new_order], incoming_ids[new_order]
    indexed = {label: row for row, label in enumerate(old_ids)}
    require(set(labels) <= set(indexed), "Missing true old class centroid")
    true_rows = np.array([indexed[label] for label in labels], dtype=int)
    normalized_old = _normalize(old)
    if len(z):
        original = score_rcm(z, labels, old, old_ids, new, incoming_ids)
        a, b, closest_incoming = (original[c] for c in ("incoming_similarity", "own_similarity", "predicted_culprit"))
    else:
        _normalize(new)
        a, b, closest_incoming = np.empty(0), np.empty(0), incoming_ids[:0]

    alternatives = _normalize(z) @ normalized_old.T
    rows = np.arange(len(z))
    alternatives[rows, true_rows] = -np.inf
    nearest = alternatives.argmax(axis=1)
    c = alternatives[rows, nearest]
    rcm2, old_margin = a - b, c - b
    return dict(A=a, B=b, C=c, rcm2=rcm2, rcm3=np.maximum(rcm2, old_margin),
                old_margin=old_margin, incoming_only=a, max_competitor_only=np.maximum(a, c),
                closest_incoming_label=closest_incoming, closest_old_label=old_ids[nearest],
                expanded_max_source=np.where(a > c, "A", np.where(c > a, "C", "tie")))


def build_frozen_scores(frozen, manifest, frame, *, eligible_only=True):
    """Build means from raw training vectors and validate A, B and RCM2 against the saved scores."""
    active = manifest["cwe_to_active_id"]
    inverse = manifest["active_id_to_cwe"]
    original = manifest["active_to_original"]
    old_ids = sorted(active[cwe] for cwe in manifest["old_cwes"])
    new_ids = sorted(active[cwe] for cwe in manifest["incoming_cwes"])
    require(len(old_ids) >= 2, "At least two old classes required")
    old_labels = [original[str(i)] for i in old_ids]
    new_labels = [original[str(i)] for i in new_ids]
    require(bool(new_labels), "At least one incoming class required")
    old, incoming, test = (frozen[name] for name in ("old_train", "selected_incoming", "old_test"))
    require(np.array_equal(test["ids"], frame.index), "Frozen test embeddings are not CVE-aligned")
    old_centers, old_counts = class_centroids(old["embeddings"], old["labels"], old_labels)
    new_centers, new_counts = class_centroids(incoming["embeddings"], incoming["labels"], new_labels)
    centers = np.concatenate([old_centers, new_centers])
    unit_centers = _normalize(centers)
    centroid_rows = []
    for group, ids, labels, counts in (("old", old_ids, old_labels, old_counts),
                                       ("incoming", new_ids, new_labels, new_counts)):
        for active_id, label in zip(ids, labels):
            centroid_rows.append(dict(vector_row=len(centroid_rows), group=group, cwe_id=inverse[str(active_id)],
                                      active_label=active_id, original_label=label, training_count=counts[str(label)]))
    print(f"Centroids: {len(old_ids)} old ({sum(old_counts.values())} rows), "
          f"{len(new_ids)} incoming ({sum(new_counts.values())} rows)", flush=True)

    components = score_components(test["embeddings"], frame.true_label.to_numpy(), old_centers,
                                  old_ids, new_centers, new_ids)
    errors = {}
    for computed, saved in (("A", "incoming_similarity"), ("B", "own_similarity"), ("rcm2", "rcm")):
        difference = np.abs(components[computed] - frame[saved].to_numpy())
        errors[computed] = float(difference.max(initial=0))
        require(np.allclose(components[computed], frame[saved], atol=2e-6, rtol=2e-6),
                f"Training-centroid score reproduction failed for {computed} ({saved}); max error {errors[computed]:.3g}")
    for group in ("old", "incoming"):
        components[f"closest_{group}_cwe"] = [inverse[str(i)] for i in components[f"closest_{group}_label"]]
    require(components["closest_incoming_cwe"] == frame.predicted_culprit_cwe.tolist(),
            "Recomputed closest incoming CWE differs from saved score cache")
    print(f"Score checks passed for {len(frame)} old tests (A, B, RCM2, closest incoming CWE)", flush=True)
    scores = frame[["cve_id", "cwe_id", "true_label", "original_label", "old_prediction", "eligible"]].copy()
    for name, values in components.items():
        scores[name] = values
    scores["softmax"] = frame.softmax_margin_risk
    if eligible_only:
        scores = scores.loc[scores.eligible == 1].copy()
    return scores, pd.DataFrame(centroid_rows), centers, unit_centers, errors


def alternating_order(rcm_order, softmax_order):
    """Return the full RCM-first union and the source rank of each selection."""
    lists = (rcm_order, softmax_order)
    positions = [0, 0]
    selected, seen, trace = [], set(), []
    turn = 0
    skipped = 0
    while any(pos < len(order) for pos, order in zip(positions, lists)):
        order = lists[turn]
        while positions[turn] < len(order):
            sample = order[positions[turn]]
            positions[turn] += 1
            if sample in seen:
                skipped += 1
                continue
            seen.add(sample)
            selected.append(sample)
            trace.append(dict(source="rcm" if turn == 0 else "softmax",
                              source_rank=positions[turn], duplicates_skipped=skipped))
            skipped = 0
            break
        turn = 1 - turn
    return selected, trace


def make_rankings(scores):
    """Return per-method index orders, long-form rankings, and fusion audit rows."""
    ids = scores.cve_id.to_numpy(dtype=str)
    require(len(set(ids)) == len(ids), "Rankings require unique CVE IDs")
    orders, traces = {}, []
    for method in METHODS:
        if method in FUSIONS:
            order, trace = alternating_order(orders[FUSIONS[method]], orders["softmax"])
            orders[method] = np.asarray(order, dtype=int)
            traces.extend(dict(method=method, rank=rank, cve_id=ids[index], **row)
                          for rank, (index, row) in enumerate(zip(order, trace), 1))
        else:
            orders[method] = stable_order(scores[method], ids)
        require(np.array_equal(np.sort(orders[method]), np.arange(len(ids))),
                f"Ranking is not a full permutation: {method}")
    ranks = pd.concat([pd.DataFrame(dict(method=method, rank=np.arange(1, len(ids) + 1), cve_id=ids[order]))
                       for method, order in orders.items()], ignore_index=True)
    trace_columns = ["method", "rank", "cve_id", "source", "source_rank", "duplicates_skipped"]
    return orders, ranks, pd.DataFrame(traces, columns=trace_columns)
