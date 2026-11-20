"""Evaluate fixed full-cohort orders against each saved update independently."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .artifacts import require

SUBTYPES = ("old_to_old", "old_to_incoming")
COMPARISONS = (
    ("rcm3", "rcm2"),
    ("rcm3", "old_margin"),
    ("rcm3_softmax", "rcm2_softmax"),
    ("rcm3_softmax", "softmax"),
    ("rcm3_softmax", "rcm3"),
    ("rcm2", "incoming_only"),
    ("rcm3", "max_competitor_only"),
)
COUNT_FIELDS = ("regressions_found", "old_to_old_found", "old_to_incoming_found")
RECALL_FIELDS = ("regression_recall", "old_to_old_recall", "old_to_incoming_recall")
TOTAL_FIELDS = ("total_regressions", "total_old_to_old", "total_old_to_incoming")


def fraction(numer, denom):
    a, b = np.broadcast_arrays(numer, denom)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def budget_size(n, pct):
    require(n >= 0 and np.isfinite(pct) and 0 <= pct <= 100, "Budget must be in [0, 100] and population nonnegative")
    return min(n, math.ceil(n * pct / 100))


def discovery_curve(ordered_categories):
    categories = np.asarray(ordered_categories)
    require(categories.ndim == 1 and np.isin(categories, ("still_correct", *SUBTYPES)).all(),
            "Discovery curves require eligible outcomes")
    k = np.arange(len(categories) + 1)
    old, incoming = (np.r_[0, np.cumsum(categories == subtype)] for subtype in SUBTYPES)
    found = old + incoming
    totals = (found[-1], old[-1], incoming[-1])
    counts = (found, old, incoming)
    curve = pd.DataFrame(dict(eligible_tests=len(categories), tests_selected=k, actual_budget_pct=100 * k / len(categories) if len(categories) else 0.0,
                              selection_precision=fraction(found, k)))
    for count_field, recall_field, total_field, values, total in zip(COUNT_FIELDS, RECALL_FIELDS, TOTAL_FIELDS, counts, totals):
        curve[count_field] = values
        curve[recall_field] = fraction(values, total)
        curve[total_field] = total
    return curve


def random_reference(curve):
    """Expected discovery of a uniformly random k-element subset."""
    proportion = curve.actual_budget_pct.to_numpy() / 100
    reference = curve[["eligible_tests", "tests_selected", "actual_budget_pct", *TOTAL_FIELDS]].copy()
    for count, recall, total in zip(COUNT_FIELDS, RECALL_FIELDS, TOTAL_FIELDS):
        reference[count] = proportion * curve[total]
        reference[recall] = np.where(curve[total] > 0, proportion, np.nan)
    reference["selection_precision"] = fraction(reference.regressions_found, reference.tests_selected)
    return reference


def summarize_curve(curve):
    n = int(curve.tests_selected.iat[-1])
    total = int(curve.total_regressions.iat[-1])
    if total == 0:
        return dict(discovery_auc=np.nan, tests_for_80pct_recall=np.nan, budget_pct_for_80pct_recall=np.nan)
    target = (4 * total + 4) // 5
    k = int(np.searchsorted(curve.regressions_found, target))
    auc = np.trapezoid(curve.regression_recall, curve.actual_budget_pct / 100)
    return dict(discovery_auc=float(auc), tests_for_80pct_recall=k, budget_pct_for_80pct_recall=100 * k / n)


def per_cwe_metrics(old_cwes, class_index, selected, outcomes, totals):
    m = len(old_cwes)
    frame = pd.DataFrame(dict(cwe_id=old_cwes, eligible_tests=np.bincount(class_index, minlength=m),
                              tests_selected=np.bincount(class_index[selected], minlength=m)))
    for count, recall, total, mask, denominators in zip(COUNT_FIELDS, RECALL_FIELDS, TOTAL_FIELDS, outcomes, totals):
        frame[count] = np.bincount(class_index[selected & mask], minlength=m)
        frame[total] = denominators
        frame[recall] = fraction(frame[count], denominators)
    frame["selection_precision"] = fraction(frame.regressions_found, frame.tests_selected)
    return frame


def paired_selection(proposed, comparator, categories):
    flips = np.isin(categories, SUBTYPES)
    only_proposed = proposed & ~comparator
    only_comparator = comparator & ~proposed
    gained = only_proposed & flips
    lost = only_comparator & flips
    new_nonregressing = only_proposed & ~flips
    overlap = proposed & comparator
    additional = int(np.count_nonzero(proposed & flips) - np.count_nonzero(comparator & flips))
    require(additional == gained.sum() - lost.sum(), "Paired gain/loss accounting failed")
    return dict(gained=gained, lost=lost, new_nonregressing=new_nonregressing, overlap=overlap)


def paired_tables(old_cwes, class_index, categories, selected, proposed, comparator, example_fields):
    masks = paired_selection(selected[proposed], selected[comparator], categories)
    m = len(old_cwes)
    cwe = pd.DataFrame(dict(cwe_id=old_cwes))
    overall = {}
    for name, mask in masks.items():
        cwe[name] = np.bincount(class_index[mask], minlength=m)
        overall[name] = int(mask.sum())

    flips = np.isin(categories, SUBTYPES)
    for subtype, regression_mask in (("regressions", flips), *((name, categories == name) for name in SUBTYPES)):
        per_cwe_total = np.bincount(class_index[regression_mask], minlength=m)
        gain = masks["gained"] & regression_mask
        loss = masks["lost"] & regression_mask
        cwe[f"gained_{subtype}"] = np.bincount(class_index[gain], minlength=m)
        cwe[f"lost_{subtype}"] = np.bincount(class_index[loss], minlength=m)
        delta = cwe[f"gained_{subtype}"] - cwe[f"lost_{subtype}"]
        overall[f"total_{subtype}"] = int(regression_mask.sum())
        cwe[f"total_{subtype}"] = per_cwe_total
        overall[f"additional_{subtype}"] = int(gain.sum() - loss.sum())
        cwe[f"additional_{subtype}"] = delta
        recall_field = "recall_difference_pp" if subtype == "regressions" else f"{subtype}_recall_difference_pp"
        overall[recall_field] = float(fraction(100 * overall[f"additional_{subtype}"], regression_mask.sum()))
        cwe[recall_field] = fraction(100 * delta, per_cwe_total)
        if subtype != "regressions":
            overall[f"gained_{subtype}"] = int(gain.sum())
            overall[f"lost_{subtype}"] = int(loss.sum())
    overall["selected_set_jaccard"] = float(fraction(overall["overlap"],
                                                     np.count_nonzero(selected[proposed] | selected[comparator])))
    records = pd.concat([example_fields.loc[masks[event]].assign(event=event)
                         for event in ("gained", "lost", "new_nonregressing")], ignore_index=True)
    return overall, cwe, records


def evaluate_run(run, cohorts, orders, budgets, *, comparisons=COMPARISONS, curve_summary=summarize_curve):
    """Use the same frozen rank arrays for each run, joining outcomes by CVE ID."""
    frame = run.frame.loc[cohorts.index]
    categories = frame.category.to_numpy(dtype=str)
    old_cwes = run.manifest["old_cwes"]
    class_index = pd.Categorical(frame.cwe_id, categories=old_cwes).codes
    require((class_index >= 0).all(), "Eligible cohorts must contain only old CWEs")
    outcomes = (np.isin(categories, SUBTYPES), *(categories == subtype for subtype in SUBTYPES))
    totals = tuple(np.bincount(class_index[mask], minlength=len(old_cwes)) for mask in outcomes)
    example_fields = frame[["cve_id", "cwe_id", "updated_prediction_cwe", "category"]].join(
        cohorts[["expanded_max_source", "closest_incoming_cwe", "closest_old_cwe"]])
    n = len(frame)
    keys = dict(strategy=run.strategy, seed=run.seed)
    tables = {name: [] for name in ("discovery_curves", "named_budgets", "whole_curve", "random_reference",
                                    "per_cwe", "comparisons", "per_cwe_comparisons", "selection_changes")}
    ks = [budget_size(n, pct) for pct in budgets]
    for method, order in orders.items():
        curve = discovery_curve(categories[order])
        require(curve.tests_selected.iat[-1] == n and curve.regressions_found.iat[-1] == outcomes[0].sum(),
                f"Full-budget totals differ for {method}")
        tables["discovery_curves"].append(curve.assign(**keys, method=method))
        tables["named_budgets"].append(curve.iloc[ks].assign(**keys, method=method, budget_pct=budgets))
        tables["whole_curve"].append(pd.DataFrame([dict(**keys, method=method, **curve_summary(curve))]))
    tables["random_reference"].append(random_reference(curve).assign(**keys))

    for pct, k in zip(budgets, ks):
        budget_keys = dict(**keys, budget_pct=pct, actual_budget_pct=100 * k / n if n else 0.0, tests_selected=k)
        selected = {}
        for method, order in orders.items():
            mask = np.zeros(n, dtype=bool)
            mask[order[:k]] = True
            require(mask.sum() == k, f"Budget cardinality mismatch: {method} / {pct}%")
            selected[method] = mask
            tables["per_cwe"].append(per_cwe_metrics(old_cwes, class_index, mask, outcomes, totals)
                                     .rename(columns={"tests_selected": "cwe_tests_selected"})
                                     .assign(**budget_keys, method=method))
        for proposed, comparator in comparisons:
            pair_keys = dict(**budget_keys, proposed=proposed, comparator=comparator)
            overall, cwe, records = paired_tables(old_cwes, class_index, categories, selected,
                                                   proposed, comparator, example_fields)
            tables["comparisons"].append(pd.DataFrame([dict(**pair_keys, **overall)]))
            tables["per_cwe_comparisons"].append(cwe.assign(**pair_keys))
            tables["selection_changes"].append(records.assign(**pair_keys))
    return {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}


def seed_summary(table, keys, metrics):
    """Summarize already-paired seed rows. Pandas uses sample SD (ddof=1)."""
    long = table.melt(id_vars=keys, value_vars=metrics, var_name="metric", value_name="value")
    grouped = long.groupby([*keys, "metric"], sort=False)["value"]
    return grouped.agg(mean="mean", sample_sd="std", defined_runs="count").reset_index()
