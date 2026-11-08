"""Optional RCM research analyses: budgets, ablation, diagnosis and mechanisms.

Pure analytical helpers. The primary scoring algorithm lives in rcm.scoring.
"""
from __future__ import annotations

# ===== rcm/diagnostics.py =====
"""Pure-Numpy budget sensitivity and CWE-level regression diagnostics."""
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


# ===== rcm/ablation.py =====
"""Evaluation-only CWE exclusions and paired bootstrap comparisons.

No model retraining, embedding recomputation, or test-outcome-based score tuning.
"""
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


# ===== rcm/diagnosis.py =====
"""Pure evaluation helpers for RQ2: destination hypotheses and class risk."""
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


# ===== rcm/mechanism.py =====
"""Experiment 4: evaluation-only diagnostics of RCM and regression pathways.

All rankings use PRE-update scores. Outcome labels are used only to evaluate
the rankings and describe observations, not to tune or change RCM.
"""
import numpy as np

from rcm.evaluation import ranking_metrics

MECHANISM_BUDGETS = (0.01, 0.05, 0.10, 0.20)
METHODS = {
    "RCM": "rcm",
    "Incoming A": "incoming_similarity",
    "Own distance -B": "own_similarity",
    "Softmax": "softmax_margin_risk",
}


def parse_eligible(rows, old_count):
    """Check row consistency and return aligned, previously correct old tests."""
    if old_count < 1:
        raise ValueError("old_count must be positive")
    if not rows or len({r["cve_id"] for r in rows}) != len(rows):
        raise ValueError("Empty data or duplicate CVE IDs")
    clean = []
    for r in rows:
        truth = int(r["true_label"])
        old_pred = int(r["old_prediction"])
        new_pred = int(r["updated_prediction"])
        correct = int(r["old_correct"])
        flip = int(r["negative_flip"])
        if truth < 0 or truth >= old_count:
            raise ValueError("Expected only old-class test rows")
        if correct != int(old_pred == truth):
            raise ValueError(f"Inconsistent old correctness for {r['cve_id']}")
        if flip != int(correct == 1 and new_pred != truth):
            raise ValueError(f"Inconsistent negative flip for {r['cve_id']}")
        if correct:
            clean.append(r)
    if not clean:
        raise ValueError("No originally correct old tests")
    return clean


def score_arrays(rows):
    values = {}
    for name, key in METHODS.items():
        values[name] = np.array([
            -float(r[key]) if name == "Own distance -B" else float(r[key])
            for r in rows
        ], dtype=float)
        if not np.isfinite(values[name]).all():
            raise ValueError(f"Nonfinite scores: {name}")
    if not np.allclose(values["RCM"], values["Incoming A"] + values["Own distance -B"],
                       rtol=1e-4, atol=1e-5):
        raise ValueError("Stored RCM does not match A minus B")
    return values


def flip_masks(rows, old_count):
    flipped = np.array([bool(int(r["negative_flip"])) for r in rows])
    dest = np.array([int(r["updated_prediction"]) for r in rows])
    return {
        "all_flips": flipped,
        "old_to_incoming": flipped & (dest >= old_count),
        "old_to_old": flipped & (dest < old_count),
    }


def metrics_by_type(masks, scores):
    """Each subtype is a positive-vs-unchanged comparison.

    All other flip subtypes are excluded, rather than treated as negatives.
    The eligible cohort and negative set then agree across subtype evaluations.
    """
    all_flips = masks["all_flips"]
    result = {}
    for kind, positive in masks.items():
        population = np.ones(len(all_flips), dtype=bool) if kind == "all_flips" else (
            (~all_flips) | positive
        )
        n_pos = int(positive.sum())
        n_neg = int((population & ~all_flips).sum())
        if not n_pos or not n_neg:
            result[kind] = {"positives": n_pos, "unchanged": n_neg,
                            "metrics": None, "note": "Not enough positive and negative cases"}
            continue
        result[kind] = {
            "positives": n_pos, "unchanged": n_neg,
            "metrics": {
                name: ranking_metrics(positive[population], score[population],
                                      top_fractions=MECHANISM_BUDGETS)
                for name, score in scores.items()
            },
            "note": "Subtype vs unchanged; competing flip type excluded",
        }
    return result


def subtype_discovery_at_global_budget(masks, scores, budgets=MECHANISM_BUDGETS):
    """At global budget k, count discoveries of BOTH subtypes in one ranking.

    Avoids misinterpreting subtype-specific AUROC/AP as the operational budget.
    """
    n = len(masks["all_flips"])
    report = []
    for method, score in scores.items():
        order = np.argsort(-score, kind="stable")
        for budget in budgets:
            k = max(1, int(np.ceil(n * budget)))
            selected = order[:k]
            entry = {"method": method, "budget_pct": budget * 100, "tests_run": k}
            for kind, label in masks.items():
                found = int(label[selected].sum())
                total = int(label.sum())
                entry[kind + "_found"] = found
                entry[kind + "_recall"] = found / total if total else None
            report.append(entry)
    return report


def summarize_score_distributions(masks, scores):
    """Descriptive score means/quantiles; no post-hoc score selection."""
    groups = {
        "unchanged": ~masks["all_flips"],
        "old_to_incoming": masks["old_to_incoming"],
        "old_to_old": masks["old_to_old"],
    }
    result = []
    for group, mask in groups.items():
        for method, values in scores.items():
            v = values[mask]
            result.append({
                "group": group, "method": method, "count": int(v.size),
                "mean": float(v.mean()) if v.size else None,
                "median": float(np.median(v)) if v.size else None,
                "p10": float(np.quantile(v, .1)) if v.size else None,
                "p90": float(np.quantile(v, .9)) if v.size else None,
            })
    return result


def missed_examples(rows, masks, scores, *, budgets=MECHANISM_BUDGETS, focus_cwes=None):
    """Examples the RCM global Top-10% misses, with all score ranks.

    These are descriptive cases, not supervised training examples.
    """
    n = len(rows)
    order = {name: np.argsort(-v, kind="stable") for name, v in scores.items()}
    ranks = {}
    for name, idx in order.items():
        rank = np.empty(n, dtype=int)
        rank[idx] = np.arange(1, n + 1)
        ranks[name] = rank
    cutoff = max(1, int(np.ceil(n * .10)))
    output = []
    for i, r in enumerate(rows):
        if not masks["all_flips"][i] or ranks["RCM"][i] <= cutoff:
            continue
        cwe = (focus_cwes or {}).get(int(r["true_label"]), str(r["true_label"]))
        output.append({
            "cve_id": r["cve_id"], "original_cwe": cwe,
            "updated_destination": int(r["updated_prediction"]),
            "regression_type": "old_to_incoming" if masks["old_to_incoming"][i] else "old_to_old",
            "rcm": float(scores["RCM"][i]),
            "incoming_A": float(scores["Incoming A"][i]),
            "own_B": -float(scores["Own distance -B"][i]),
            "softmax_risk": float(scores["Softmax"][i]),
            "rcm_rank": int(ranks["RCM"][i]),
            "softmax_rank": int(ranks["Softmax"][i]),
            "rcm_percentile_from_top": float(ranks["RCM"][i] / n),
            "softmax_percentile_from_top": float(ranks["Softmax"][i] / n),
        })
    # Inspect cases that softmax would have tested earliest.
    return sorted(output, key=lambda r: (r["softmax_rank"], r["rcm_rank"]))
