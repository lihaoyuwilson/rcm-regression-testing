"""Full-prefix metrics and matched contrasts for the final ranking study."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .artifacts import require
from .final_ranking_inputs import COUNTS, REPLAY
from .variant_evaluation import (COMPARISONS, COUNT_FIELDS, RECALL_FIELDS, SUBTYPES, budget_size,
                                 evaluate_run, fraction, seed_summary, summarize_curve)

PRIMARY = "rcm2_softmax"
CHALLENGER = "rcm3_softmax"
PRIMARY_BUDGET = 5
HYBRID_PAIRS = ((PRIMARY, "softmax"), (CHALLENGER, PRIMARY), (CHALLENGER, "softmax"))
FINAL_PAIRS = (*HYBRID_PAIRS, *(pair for pair in COMPARISONS if pair not in HYBRID_PAIRS), (PRIMARY, "rcm2"))
TARGETS = (50, 80, 90, 95)
GROUP = ["incoming_count", "strategy"]
RUN = [*GROUP, "seed"]
PAIR = ["proposed", "comparator", "budget_pct"]
SUBTYPE_PRECISIONS = [f"{subtype}_selection_precision" for subtype in SUBTYPES]
PRECISIONS = ["selection_precision", *SUBTYPE_PRECISIONS]


def target_metrics(curve):
    metrics = summarize_curve(curve)
    n = int(curve.tests_selected.iat[-1])
    found = curve.regressions_found.to_numpy()
    for target in (p for p in TARGETS if p != 80):
        k = int(np.searchsorted(found, (target * int(found[-1]) + 99) // 100)) if found[-1] else np.nan
        metrics[f"tests_for_{target}pct_recall"] = k
        metrics[f"budget_pct_for_{target}pct_recall"] = 100 * k / n if n else np.nan
    return metrics


def evaluate_condition(condition, run, cohort, orders, budgets):
    tables = evaluate_run(run, cohort, orders, budgets, comparisons=FINAL_PAIRS, curve_summary=target_metrics)
    for name in ("discovery_curves", "named_budgets", "random_reference", "per_cwe"):
        table = tables[name]
        k = table["cwe_tests_selected" if name == "per_cwe" else "tests_selected"]
        for subtype in SUBTYPES:
            table[f"{subtype}_selection_precision"] = fraction(table[f"{subtype}_found"], k)
    random = tables["random_reference"].assign(method="random")
    random_named = random.iloc[[budget_size(len(cohort), pct) for pct in budgets]].assign(budget_pct=budgets)
    tables["named_budgets"] = pd.concat([tables["named_budgets"], random_named], ignore_index=True)
    n = len(cohort)
    defined = bool(random.total_regressions.iat[-1])
    random_whole = dict(strategy=run.strategy, seed=run.seed, method="random", discovery_auc=0.5 if defined else np.nan)
    for pct in TARGETS:
        k = budget_size(n, pct) if defined else np.nan
        random_whole[f"tests_for_{pct}pct_recall"] = k
        random_whole[f"budget_pct_for_{pct}pct_recall"] = 100 * k / n if n else np.nan
    tables["whole_curve"].loc[len(tables["whole_curve"])] = random_whole
    support = run.frame.cwe_id.value_counts()
    tables["per_cwe"]["held_out_old_tests"] = tables["per_cwe"].cwe_id.map(support).fillna(0).astype(int)
    for table in tables.values():
        table.insert(0, "incoming_count", condition.incoming_count)
    return tables


def old_margin_agreement(cohort, orders, budgets):
    n = len(cohort)
    a_rank, c_rank = (np.argsort(orders[m]) + 1 for m in ("rcm3", "old_margin"))
    displacement = a_rank - c_rank
    exact = int((cohort.rcm3 == cohort.old_margin).sum())
    close = int(np.isclose(cohort.rcm3, cohort.old_margin, atol=2e-6, rtol=2e-6).sum())
    base = dict(eligible_tests=n, exact_equal_scores=exact, equal_scores_within_tolerance=close,
                exact_equal_share=exact / n if n else None,
                identical_rank_share=float((displacement == 0).mean()) if n else None,
                spearman_rank=float(1 - 6 * np.square(displacement, dtype=float).sum() / (n * (n**2 - 1))) if n > 1 else None,
                mean_absolute_rank_change=float(np.abs(displacement).mean()) if n else None,
                **{f"{source}_count": int((cohort.expanded_max_source == source).sum()) for source in ("A", "C", "tie")})
    rows = []
    for pct in budgets:
        k = budget_size(n, pct)
        intersection = int(((a_rank <= k) & (c_rank <= k)).sum())
        rows.append(dict(**base, budget_pct=pct, tests_selected=k, actual_budget_pct=100 * k / n if n else 0,
                         selected_overlap=intersection, selected_set_jaccard=intersection / (2*k - intersection) if k else None))
    return pd.DataFrame(rows)


def dominance_tables(tables):
    pairs = tables["comparisons"]
    pairs = pairs.loc[pairs.proposed.isin(("rcm3", CHALLENGER)) | pairs.comparator.isin(("rcm3", CHALLENGER))]
    keys = [*RUN, *PAIR]
    events = tables["selection_changes"]
    events = events.loc[events.event.isin(("gained", "lost"))]
    columns = pd.MultiIndex.from_product([["A", "C", "tie"], SUBTYPES, ["gained", "lost"]],
                                        names=["expanded_max_source", "category", "event"])
    index = pd.MultiIndex.from_frame(pairs[keys])
    counts = events.groupby([*keys, *columns.names]).size().unstack(list(columns.names), fill_value=0)
    counts = counts.reindex(index=index, columns=columns, fill_value=0)
    for event in ("gained", "lost"):
        require(np.array_equal(counts.xs(event, axis=1, level="event").sum(axis=1), pairs[event]),
                f"Expanded dominance counts do not reconcile to {event} events")
    counts.columns = ["_".join(column) for column in columns]
    return counts.reset_index()


def expanded_cwe_concentration(cwe):
    expanded = cwe.loc[cwe.proposed.isin(("rcm3", CHALLENGER)) | cwe.comparator.isin(("rcm3", CHALLENGER))]
    keys = [*RUN, *PAIR, "event"]
    events = expanded.melt(id_vars=[*RUN, *PAIR, "cwe_id"], value_vars=["gained", "lost"], var_name="event",
                           value_name="regressions")
    events["cwes_with_events"] = (events.regressions > 0).astype(int)
    totals = events.groupby(keys, sort=False).agg(total=("regressions", "sum"), affected_cwes=("cwes_with_events", "sum"))
    top = (events.sort_values(["regressions", "cwe_id"], ascending=[False, True])
           .drop_duplicates(keys).set_index(keys)[["cwe_id", "regressions"]]
           .rename(columns={"cwe_id": "leading_cwe", "regressions": "leading_cwe_count"}))
    result = totals.join(top)
    result.loc[result.total == 0, "leading_cwe"] = None
    result["leading_cwe_share"] = fraction(result.leading_cwe_count, result.total)
    return result.reset_index()


def summaries(tables):
    named = tables["named_budgets"]
    pair = tables["comparisons"]
    whole = tables["whole_curve"]
    pair_cwe = tables["per_cwe_comparisons"]
    cwe = tables["per_cwe"]
    exclusions = {*RUN, *PAIR, "cwe_id", "tests_selected", "actual_budget_pct"}
    metrics = ["tests_selected", "actual_budget_pct", *COUNT_FIELDS, *RECALL_FIELDS, *PRECISIONS]
    # Count effects compare recurrence of the same V0 test cohort under matched update seeds.
    sweep = named.loc[named.strategy == REPLAY]
    keys = ["method", "budget_pct", "seed"]
    reference = sweep.loc[sweep.incoming_count == 22, [*keys, *metrics]]
    matched = sweep.loc[sweep.incoming_count.isin(COUNTS[:-1])].merge(
        reference, on=keys, suffixes=("", "_reference"), validate="many_to_one")
    require(len(matched) == len(sweep) - len(reference), "Missing seed match for the c22 replay reference")
    count_metrics = ["regression_recall", "old_to_old_recall", "old_to_incoming_recall"]
    for metric in count_metrics:
        matched[f"{metric}_difference_pp"] = 100 * (matched[metric] - matched[f"{metric}_reference"])
    matched["findings_difference"] = matched.regressions_found - matched.regressions_found_reference
    matched["reference_incoming_count"] = 22
    scaled = [f"{metric}_difference_pp" for metric in count_metrics] + ["findings_difference"]
    count_keys = ["incoming_count", "reference_incoming_count", "method", "budget_pct"]
    return dict(
        named_budget_seed_summary=seed_summary(named, [*GROUP, "method", "budget_pct"], metrics),
        whole_curve_seed_summary=seed_summary(whole, [*GROUP, "method"],
                                              [c for c in whole if c not in {*RUN, "method"}]),
        paired_seed_summary=seed_summary(pair, [*GROUP, *PAIR], [c for c in pair if c not in exclusions]),
        per_cwe_paired_seed_summary=seed_summary(pair_cwe, [*GROUP, *PAIR, "cwe_id"],
                                                 [c for c in pair_cwe if c not in exclusions]),
        per_cwe_seed_summary=seed_summary(cwe, [*GROUP, "method", "budget_pct", "cwe_id"],
                                         ["held_out_old_tests", "eligible_tests", "cwe_tests_selected", *COUNT_FIELDS, *RECALL_FIELDS, *PRECISIONS]),
        paired_replay_count_effects=matched[[*count_keys, "seed", *scaled]],
        paired_replay_count_seed_summary=seed_summary(matched, count_keys, scaled),
    )
