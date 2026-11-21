"""Write the observed tradeoffs and the frozen ranking handoff."""
from __future__ import annotations

import pandas as pd

from rcm.experiments.artifacts import write_json

from .final_ranking_inputs import REPLAY
from .final_ranking_metrics import CHALLENGER, GROUP, HYBRID_PAIRS, PRIMARY, PRIMARY_BUDGET, TARGETS
from .variant_pipeline import SCORING_SETTINGS
from .variant_report import number

FORMULAS = {
    "rcm2": "A - B", "softmax": "saved V0 1 - (p_top1 - p_top2)", "rcm3": "max(A, C) - B",
    "rcm2_softmax": "alternate rcm2 and softmax with rcm2 first",
    "rcm3_softmax": "alternate rcm3 and softmax with rcm3 first",
    "old_margin": "C - B", "incoming_only": "A", "max_competitor_only": "max(A, C)",
}
COMPONENTS = {
    "A": "maximum cosine to an active incoming training centroid",
    "B": "cosine to the true old class training centroid",
    "C": "maximum cosine to another old training centroid, explicitly excluding the true class",
}
REPLAY_LIMIT = "Testing-budget percentages do not establish replay fractions or replay effectiveness."
NEXT_STUDY = "Test CVE IDs must never enter replay training. Scoring and eligibility for the old TRAINING pool and the prioritized-replay intervention belong to the next experiment."


def key_label(count, strategy):
    return f"Replay sweep · c{count}" if strategy == REPLAY else f"c22 · {strategy.replace('_', ' ')}"


def cells(*values):
    return "| " + " | ".join(map(str, values)) + " |"


def finite(value):
    return None if pd.isna(value) else float(value)


def write_report(output, tables, config):
    pairs = tables["comparisons"]
    named = tables["named_budgets"]
    whole = tables["whole_curve"]
    agreement = tables["old_margin_agreement"].query("budget_pct == @PRIMARY_BUDGET")
    p5 = named.query("budget_pct == @PRIMARY_BUDGET and method == @PRIMARY").iloc[0]
    lines = [
        "# Final ranking robustness", "",
        f"The study matched 18 saved V1 runs over {int(p5.eligible_tests):,} V0-correct held-out old tests. "
        f"At the primary named 5% budget, each method selected {int(p5.tests_selected):,} tests ({p5.actual_budget_pct:.4f}% actual).",
        "",
    ]
    if config.allow_synthetic_fixture:
        lines.insert(2, "**Synthetic fixture demonstration. These results describe fabricated outcomes.**\n")
    lines += [
        "## Hybrid evidence at 5%", "",
        "Each row compares matched prefixes within the same update. Recall differences use percentage points. "
        "The +/0/− column counts defined seeds with positive, zero and negative differences. Gains and losses are exclusive regressions averaged per seed.",
        "",
        "| Condition | Proposed − comparator | Mean pp | Sample SD | Defined | +/0/− | Gains | Losses |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    at5 = pairs.loc[pairs.budget_pct == PRIMARY_BUDGET]
    for (count, strategy), block in at5.groupby(GROUP, sort=False):
        for proposed, comparator in HYBRID_PAIRS:
            rows = block.loc[(block.proposed == proposed) & (block.comparator == comparator)]
            diffs = rows.recall_difference_pp
            directions = "/".join(str(int(mask.sum())) for mask in (diffs > 0, diffs == 0, diffs < 0))
            lines.append(cells(key_label(count, strategy), f"{proposed} − {comparator}", number(diffs.mean(), "+.2f"),
                               number(diffs.std()), diffs.count(), directions, number(rows.gained.mean()), number(rows.lost.mean())))
    lines += [""]
    for proposed, comparator in HYBRID_PAIRS:
        contrast = at5.loc[(at5.proposed == proposed) & (at5.comparator == comparator)]
        means = contrast.groupby(GROUP, sort=False).recall_difference_pp.mean()
        directions = [int(mask.sum()) for mask in (means > 0, means == 0, means < 0, means.isna())]
        lines.append(
            f"- **{proposed} versus {comparator}.** Seed-mean recall differences were positive in "
            f"{directions[0]} conditions, tied in {directions[1]}, negative in {directions[2]}, and undefined in {directions[3]}."
        )
    lines += [
        "", "Positive differences describe more regression discovery for the proposed method at equal testing cost. "
        "The c22 replay result is the shared reference for the replay sweep and strategy comparison.", "",
        "## Budget-dependent differences", "",
        "The signed ranges span the six condition-specific seed means. Conditions are summarized separately in the CSVs. "
        "Missing entries indicate undefined recall in every condition.", "",
        "| Named budget | Actual budget | Original hybrid − Softmax (pp) | Challenger − original hybrid (pp) | Challenger − Softmax (pp) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for budget, block in pairs.groupby("budget_pct", sort=True):
        ranges = []
        for proposed, comparator in HYBRID_PAIRS:
            rows = block.loc[(block.proposed == proposed) & (block.comparator == comparator)]
            means = rows.groupby(GROUP).recall_difference_pp.mean()
            low, high = means.min(), means.max()
            ranges.append(f"{low:+.2f} to {high:+.2f}" if pd.notna(low) else "—")
        lines.append(cells(f"{budget}%", f"{block.actual_budget_pct.iat[0]:.4f}%", *ranges))

    lines += [
        "", "## Closest old-class competition", "",
        "Old → old recall differences are computed from the shared full-cohort prefix at the named 5% budget. "
        "Score equality is exact numerical equality. Rank agreement is Spearman correlation over the deterministic full orders.", "",
        "| Condition | Expanded − original old → old (pp) | Expanded − old margin old → old (pp) | A / C / tie | Scores equal | Rank correlation | 5% Jaccard |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (count, strategy), block in at5.groupby(GROUP, sort=False):
        values = []
        for comparator in ("rcm2", "old_margin"):
            rows = block.loc[(block.proposed == "rcm3") & (block.comparator == comparator)]
            values.append(number(rows.old_to_old_recall_difference_pp.mean(), "+.2f"))
        row = agreement.loc[agreement.incoming_count == count].iloc[0]
        lines.append(cells(key_label(count, strategy), *values, f"{int(row.A_count)} / {int(row.C_count)} / {int(row.tie_count)}",
                           number(row.exact_equal_share, ".1%"), number(row.spearman_rank, ".3f"),
                           number(row.selected_set_jaccard, ".3f")))
    lines += ["", "The expanded comparisons include subtype and A/C/tie counts as well as the leading true CWE and its share "
              "of each run's exclusive changes. The heatmap shows the challenger’s gains and losses by true CWE.", "",
              "## Descriptive budget for 80% observed recall", "",
              "The table reports observed ranges across defined seeds and the smallest named budget that reached 80% in every defined seed "
              "of each condition. The target uses the first complete prefix with the required finding count.", "",
              "| Condition | Method | Tests (min–max) | Actual % (min–max) | Defined seeds | Named budget (actual) |",
              "|---|---|---:|---:|---:|---:|"]

    handoff_rows = []
    for (count, strategy), group in whole.groupby(GROUP, sort=False):
        for method in (PRIMARY, CHALLENGER, "softmax"):
            rows = group.loc[group.method == method]
            eligible = named.loc[(named.incoming_count == count) & (named.strategy == strategy) & (named.method == method)]
            valid = eligible.loc[eligible.regression_recall.notna()]
            by_budget = valid.groupby("budget_pct").agg(min_recall=("regression_recall", "min"), actual=("actual_budget_pct", "first"))
            targets = by_budget.loc[by_budget.min_recall >= 0.8]
            budget = int(targets.index[0]) if len(targets) else None
            actual = float(targets.actual.iat[0]) if len(targets) else None
            defined = int(rows.tests_for_80pct_recall.count())
            summary = {}
            for pct in TARGETS:
                tests, actuals = rows[f"tests_for_{pct}pct_recall"], rows[f"budget_pct_for_{pct}pct_recall"]
                summary[pct] = dict(min_tests=finite(tests.min()), max_tests=finite(tests.max()),
                                    mean_tests=finite(tests.mean()), min_actual_pct=finite(actuals.min()),
                                    max_actual_pct=finite(actuals.max()), mean_actual_pct=finite(actuals.mean()))
            handoff_rows.append(dict(incoming_count=int(count), strategy=strategy, method=method, defined_runs=defined,
                                     target_budget_summaries=summary, named_budget_for_80pct_all_defined=budget,
                                     actual_budget_pct_for_80pct_all_defined=actual))
            observed = summary[80]
            lines.append(cells(key_label(count, strategy), method,
                               f"{observed['min_tests']:.0f}–{observed['max_tests']:.0f}" if defined else "—",
                               f"{observed['min_actual_pct']:.2f}–{observed['max_actual_pct']:.2f}" if defined else "—",
                               f"{defined}/{len(config.update_seeds)}", f"{budget}% ({actual:.4f}%)" if budget else "—"))
    lines += [
        "", "## Limits and handoff", "",
        "These are reused exploratory outcomes from one V0 and one data split. The same CVEs recur across conditions. "
        "Three update seeds describe within-condition seed variation. Sample SD describes that spread. "
        "Incoming count changes together with class composition and incoming training volume. "
        "The evidence supports descriptive comparisons within these saved conditions.", "",
        "The handoff keeps the original hybrid as primary and the expanded hybrid as the fixed challenger.",
        "", REPLAY_LIMIT, "", NEXT_STUDY, "",
    ]
    (output / "findings.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(output / "ranking_handoff.json", dict(
        primary_method=PRIMARY, challenger=CHALLENGER, primary_named_budget_pct=PRIMARY_BUDGET,
        formulas=FORMULAS, components=COMPONENTS, scoring_and_tie_rules=SCORING_SETTINGS,
        fusion_rule="Construct a complete deterministic permutation. Start on the RCM list, advance past already selected "
                    "CVEs on each alternating turn, and use one shared prefix length at every budget.",
        centroid_inputs="Use frozen V0 final-layer CLS vectors from original old training rows and each manifest's selected incoming "
                        "training rows. Match original labels to active IDs. Mean raw training vectors per class, then L2 normalize.",
        evaluation_population="Held-out old tests with V0 prediction equal to true label. Join saved V1 outcomes by stable CVE ID.",
        budget_target_pct=80, observed_testing_budget_summaries=handoff_rows,
        synthetic_fixture=config.allow_synthetic_fixture, replay_limit=REPLAY_LIMIT, next_study=NEXT_STUDY,
    ))
