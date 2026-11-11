"""Paired evaluation with explicit denominators, sample-ID ties and nulls."""
from __future__ import annotations

import numpy as np

from rcm.evaluation import ranking_metrics
from rcm.scoring import negative_flip_labels
from rcm.workflows.score_preupdate import macro_f1
from .config import BUDGETS


METRICS = ("auroc", "average_precision", "recall_at_5pct", "recall_at_10pct",
           "budget_for_80pct_flip_recall")


def stable_order(scores, sample_ids):
    scores = np.asarray(scores, dtype=float)
    ids = np.asarray(sample_ids, dtype=str)
    if scores.ndim != 1 or ids.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Aligned finite scores and sample IDs required")
    return np.lexsort((ids, -scores))


def method_metrics(labels, scores, ids, budgets=BUDGETS):
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=float)
    order = stable_order(s, ids)
    if y.shape != s.shape:
        raise ValueError("Labels and scores must align")
    n, p = len(y), int(y.sum())
    # Original ranking_metrics uses stable score sorting: presort by stable ID.
    by_id = np.argsort(np.asarray(ids, dtype=str), kind="stable")
    if n and p:
        result = ranking_metrics(y[by_id], s[by_id], top_fractions=tuple(b / 100 for b in budgets))
    else:
        result = dict(eligible_tests=n, negative_flips=p, flip_prevalence=0.0 if n else None,
                      auroc=None, average_precision=None, discovery_auc=None,
                      tests_for_80pct_flip_recall=None, budget_for_80pct_flip_recall=None)
    result["undefined_reason"] = ("No eligible previously correct old tests" if not n else
                                  "No observed regressions; recall/AP/AUROC and budget80 undefined" if not p else
                                  "All eligible tests regressed; AUROC undefined" if p == n else None)
    cumulative = np.cumsum(y[order])
    curve = []
    for budget in budgets:
        k = min(n, max(1, int(np.ceil(n * budget / 100)))) if n else 0
        found = int(cumulative[k - 1]) if k else 0
        row = dict(budget_pct=budget, tests_selected=k, regressions_found=found,
                   recall=found / p if p else None, precision=found / k if k else None)
        curve.append(row)
        tag = str(int(round(budget)))
        result[f"recall_at_{tag}pct"] = row["recall"]
        result[f"precision_at_{tag}pct"] = row["precision"]
        result[f"flips_found_at_{tag}pct"] = found
    result["budgets"] = curve
    return result


def paired_ranking(labels, rcm, softmax, ids, budgets=BUDGETS):
    a = method_metrics(labels, rcm, ids, budgets)
    b = method_metrics(labels, softmax, ids, budgets)
    delta = {k: a[k] - b[k] if a[k] is not None and b[k] is not None else None for k in METRICS}
    comparisons = []
    for x, y in zip(a["budgets"], b["budgets"]):
        comparisons.append(dict(budget_pct=x["budget_pct"], tests_selected=x["tests_selected"],
                                rcm_regressions_found=x["regressions_found"],
                                softmax_regressions_found=y["regressions_found"],
                                rcm_recall=x["recall"], softmax_recall=y["recall"],
                                rcm_precision=x["precision"], softmax_precision=y["precision"],
                                recall_difference_pp=100 * (x["recall"] - y["recall"]) if x["recall"] is not None else None,
                                additional_regressions=x["regressions_found"] - y["regressions_found"]))
    return dict(rcm=a, softmax=b, delta_rcm_minus_softmax=delta, comparisons=comparisons,
                primary_metric="recall_at_5pct", tie_rule="score descending, stable sample ID ascending",
                budget_rule="ceil(eligible_population * budget / 100)")


def bootstrap(labels, rcm, softmax, ids, *, repetitions, seed):
    """Adapted from analysis.paired_bootstrap; same CVEs resampled for both scores.

    Repeated sample IDs retain a stable occurrence order. Degenerate replicates
    contribute only defined metrics; counts and null reasons are always saved.
    """
    y, r, s, ids = map(np.asarray, (labels, rcm, softmax, ids))
    values = {k: [] for k in METRICS}
    skipped = 0
    rng = np.random.default_rng(seed)
    if len(y) and y.any() and repetitions:
        for _ in range(repetitions):
            take = rng.integers(0, len(y), len(y))
            if not y[take].any():
                skipped += 1
                continue
            a = method_metrics(y[take], r[take], ids[take], budgets=[5, 10])
            b = method_metrics(y[take], s[take], ids[take], budgets=[5, 10])
            for key in METRICS:
                if a[key] is not None and b[key] is not None:
                    values[key].append(a[key] - b[key])
    else:
        skipped = repetitions
    return dict(seed=seed, repetitions_requested=repetitions, zero_positive_resamples=skipped,
                uncertainty="Within-run test-sample uncertainty; not variation across training seeds",
                note="Null intervals when no defined replicates; AUROC needs both outcomes",
                intervals={k: dict(lower=float(np.quantile(v, .025)) if v else None,
                                   upper=float(np.quantile(v, .975)) if v else None,
                                   mean=float(np.mean(v)) if v else None, replicates_used=len(v))
                           for k, v in values.items()})


def evaluate_run(old_rows, new_rows, old_predictions, new_predictions, scores, mapping,
                 *, budgets=BUDGETS, bootstrap_repetitions=500, bootstrap_seed=3407):
    truth = np.array([r["label"] for r in old_rows])
    incoming_truth = np.array([r["label"] for r in new_rows])
    before = scores["old_predictions"]
    if not np.array_equal(truth, scores["labels"]) or not np.array_equal(
            np.array([r["cve_id"] for r in old_rows]), scores["ids"]):
        raise ValueError("Frozen scores do not align with fixed old test cohort")
    eligible = before == truth
    flips = negative_flip_labels(truth, before, old_predictions)
    ids = scores["ids"][eligible]
    ranking = paired_ranking(flips[eligible], scores["rcm"][eligible],
                             scores["softmax_margin_risk"][eligible], ids, budgets)
    uncertainty = bootstrap(flips[eligible], scores["rcm"][eligible],
                            scores["softmax_margin_risk"][eligible], ids,
                            repetitions=bootstrap_repetitions, seed=bootstrap_seed)
    old_count = len({r["label"] for r in old_rows})
    all_y = np.concatenate([truth, incoming_truth])
    all_p = np.concatenate([old_predictions, new_predictions])
    behavior = dict(old_test_count=len(truth), eligible_old_tests=int(eligible.sum()),
                    negative_flips=int(flips.sum()), v0_old_accuracy=float(eligible.mean()),
                    v1_old_accuracy=float(np.mean(truth == old_predictions)),
                    v1_incoming_accuracy=float(np.mean(incoming_truth == new_predictions)),
                    macro_f1=macro_f1(all_y, all_p, range(len(mapping))),
                    v0_old_macro_f1=macro_f1(truth, before, range(old_count)),
                    v1_old_macro_f1=macro_f1(truth, old_predictions, range(old_count)),
                    v1_incoming_macro_f1=macro_f1(incoming_truth, new_predictions, range(old_count, len(mapping))),
                    negative_flip_rate_all_old=float(flips.mean()),
                    negative_flip_rate_previously_correct=float(flips.sum() / eligible.sum()) if eligible.any() else None,
                    old_to_old_flips=int((flips & (old_predictions < old_count)).sum()),
                    old_to_incoming_flips=int((flips & (old_predictions >= old_count)).sum()))
    per_cwe = []
    for cwe, label in mapping.items():
        mask = all_y == label
        tp = int(((all_y == label) & (all_p == label)).sum())
        fp = int(((all_y != label) & (all_p == label)).sum())
        fn = int(mask.sum()) - tp
        old_mask = truth == label
        count = int((flips & old_mask).sum())
        per_cwe.append(dict(cwe_id=cwe, active_label=label, test_count=int(mask.sum()),
                            correct=tp, precision=tp / (tp + fp) if tp + fp else None,
                            recall=tp / (tp + fn) if tp + fn else None,
                            f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                            v0_correct=int((old_mask & eligible).sum()) if label < old_count else None,
                            negative_flips=count if label < old_count else None,
                            eligible_count=int((old_mask & eligible).sum()) if label < old_count else None,
                            old_to_old_flips=int((flips & old_mask & (old_predictions < old_count)).sum()) if label < old_count else None,
                            old_to_incoming_flips=int((flips & old_mask & (old_predictions >= old_count)).sum()) if label < old_count else None))
    per_example = []
    inverse = {i: c for c, i in mapping.items()}
    for i, row in enumerate(old_rows):
        per_example.append(dict(cve_id=row["cve_id"], cwe_id=row["cwe_id"], true_label=int(truth[i]),
                                original_label=row.get("original_label", row["label"]),
                                old_prediction=int(before[i]), old_prediction_cwe=inverse[int(before[i])],
                                updated_prediction=int(old_predictions[i]),
                                updated_prediction_cwe=inverse[int(old_predictions[i])],
                                old_correct=int(eligible[i]), eligible=int(eligible[i]), negative_flip=int(flips[i]),
                                **{k: float(scores[k][i]) for k in ("rcm", "softmax_margin_risk", "incoming_similarity", "own_similarity")},
                                predicted_culprit_cwe=inverse[int(scores["predicted_culprit"][i])]))
    full_curve = []
    for method, score_key in (("rcm", "rcm"), ("softmax", "softmax_margin_risk")):
        ordered = stable_order(scores[score_key][eligible], ids)
        cumulative = np.cumsum(flips[eligible][ordered])
        for k in range(len(ordered) + 1):
            found = int(cumulative[k - 1]) if k else 0
            full_curve.append(dict(method=method, tests_selected=k,
                                   budget_pct=100 * k / len(ordered) if len(ordered) else 0,
                                   regressions_found=found,
                                   recall=found / int(flips.sum()) if flips.any() else None))
    return dict(ranking=ranking, behavior=behavior, per_cwe=per_cwe, bootstrap=uncertainty), per_example, full_curve
