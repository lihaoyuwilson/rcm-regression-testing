"""Expanded RCM (RCM3) and the alternating RCM + Softmax hybrids from Sami's study.

rcm2_softmax and rcm3_softmax start with the top test of the RCM (or RCM3)
ranking, then alternate one unique test from that ranking and one from the
Softmax-margin ranking. Rankings sort by descending score with ascending CVE
ID as the tie-break, exactly as in rcm.diagnostics.ranking_variants.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from rcm.diagnostics.ranking_variants import alternating_order
from rcm.experiments.metrics import stable_order

DEFAULT_OLD_MARGIN = Path("outputs/preupdate_seed42/old_margin_scores.csv")


def load_old_margin(path=DEFAULT_OLD_MARGIN):
    path = Path(path)
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as f:
        return {r["cve_id"]: float(r["old_margin"]) for r in csv.DictReader(f)}


def order_to_scores(order):
    """Turn a full ranking (indices, best first) into scores that reproduce it."""
    scores = np.empty(len(order), dtype=float)
    scores[np.asarray(order, dtype=int)] = np.arange(len(order), 0, -1, dtype=float)
    return scores


def hybrid_scores(ids, rcm, softmax, old_margin=None):
    """Return {method: scores} for rcm2_softmax and, given old_margin, rcm3 and rcm3_softmax."""
    ids = np.asarray(ids, dtype=str)
    rcm, softmax = np.asarray(rcm, dtype=float), np.asarray(softmax, dtype=float)
    soft_order = list(stable_order(softmax, ids))
    out = {"RCM + Softmax": order_to_scores(alternating_order(list(stable_order(rcm, ids)), soft_order)[0])}
    if old_margin is not None:
        rcm3 = np.maximum(rcm, np.asarray(old_margin, dtype=float))
        out["RCM3"] = rcm3
        out["RCM3 + Softmax"] = order_to_scores(alternating_order(list(stable_order(rcm3, ids)), soft_order)[0])
    return out
