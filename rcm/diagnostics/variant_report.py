"""Summarize observed within-run tradeoffs at the predefined primary budget."""
from __future__ import annotations

import pandas as pd

from .variant_evaluation import COMPARISONS, budget_size


def number(value, spec=".2f"):
    return "—" if pd.isna(value) else format(value, spec)


def build_report(config, n, tables, dominance, run_count):
    budget = config.primary_budget_pct
    named = tables["comparisons"].loc[lambda t: t.budget_pct == budget]
    by_cwe = tables["per_cwe_comparisons"].loc[lambda t: t.budget_pct == budget]
    primary_dominance = dominance.loc[dominance.budget_pct == budget]
    component_counts = tables["frozen_scores"].expanded_max_source.value_counts()
    k = budget_size(n, budget)
    actual = 100 * k / n if n else 0
    lines = ["# RCM variant comparison", ""]
    if config.allow_synthetic_fixture:
        lines += ["**Synthetic fixture demonstration.** Scientific interpretation requires the saved V1 experiment artifacts.", ""]
    lines += [
        f"Eight frozen rankings were evaluated against {run_count} saved outcomes. Each method selected {k:,} of the "
        f"{n:,} eligible tests at the named {budget}% budget ({actual:.4f}% actual).",
        "",
        "## Primary metric · paired Recall@5%",
        "",
        "Differences are proposed minus comparator in percentage points. Gain, loss, and net columns give mean counts per seed.",
        "",
    ]
    metric = "recall_difference_pp"
    for strategy in config.strategies:
        lines += [
            f"### {strategy.replace('_', ' ').capitalize()}",
            "",
            "| Proposed | Comparator | " + " | ".join(f"Seed {s}" for s in config.update_seeds) +
            " | Mean pp | Sample SD | Defined | Gained | Lost | Net |",
            "|---|---|" + "---:|" * (len(config.update_seeds) + 6),
        ]
        block = named.loc[named.strategy == strategy]
        for proposed, comparator in COMPARISONS:
            rows = block.loc[(block.proposed == proposed) & (block.comparator == comparator)].set_index("seed")
            differences = rows[metric]
            cells = [proposed, comparator, *[number(differences.loc[s], "+.2f") for s in config.update_seeds],
                     number(differences.mean(), "+.2f"), number(differences.std()), str(differences.count()),
                     number(rows.gained.mean()), number(rows.lost.mean()), number(rows.additional_regressions.mean(), "+.2f")]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## Incoming and old competition", "",
              "A, C and exact ties determine the expanded maximum for " +
              ", ".join(f"{int(component_counts.get(s, 0)):,} ({s})" for s in ("A", "C", "tie")) +
              " eligible examples, respectively. The tables below show how the expanded methods traded off selections at the same test count.", "",
              "| Strategy | Proposed | Comparator | A gained/lost | C gained/lost | Ties gained/lost |",
              "|---|---|---|---:|---:|---:|"]
    expanded_pairs = (("rcm3", "rcm2"), ("rcm3_softmax", "rcm2_softmax"))
    for strategy in config.strategies:
        for proposed, comparator in expanded_pairs:
            rows = primary_dominance.loc[(primary_dominance.strategy == strategy) & (primary_dominance.proposed == proposed) &
                                         (primary_dominance.comparator == comparator)]
            cells = [strategy.replace("_", " "), proposed, comparator]
            cells += [f"{rows[f'{s}_gained'].mean():.2f} / {rows[f'{s}_lost'].mean():.2f}" for s in ("A", "C", "tie")]
            lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## CWE concentration", "",
              "The entries give the number of CWEs with nonzero mean gains or losses and the leading CWE’s share of the "
              "corresponding mean count. See the per-CWE heatmaps and tables for every planned comparison.", "",
              "| Strategy | Comparison | Gains | Losses |", "|---|---|---|---|"]
    for strategy in config.strategies:
        for proposed, comparator in (*expanded_pairs, ("rcm3_softmax", "softmax")):
            rows = by_cwe.loc[(by_cwe.strategy == strategy) & (by_cwe.proposed == proposed) & (by_cwe.comparator == comparator)]
            means = rows.groupby("cwe_id", sort=True)[["gained", "lost"]].mean()
            concentration = []
            for event in ("gained", "lost"):
                values = means[event]
                total = values.sum()
                concentration.append(f"{(values > 0).sum()} CWEs · {values.idxmax()} ({values.max() / total:.0%})"
                                     if total else "0 CWEs")
            cells = [strategy.replace("_", " "), f"{proposed} vs. {comparator}", *concentration]
            lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "", "## Interpretation", "",
        "Read the paired directions both ways. Expanded RCM can raise an example’s score while moving other examples down the ranking. "
        "The two comparisons against incoming-only and max-competitor-only show the measured effect of subtracting B at a fixed budget.",
        "",
        "The update seeds share V0, the replay buffer and incoming classes. Sample SD describes the spread across the defined update seeds. "
        "The same CVEs recur across seeds and strategies. This exploratory evaluation describes these saved outcomes and provides no "
        "independent confirmation or estimate of variation across original models or incoming class selections.",
        "",
        "An em dash in this report or a blank CSV cell denotes an undefined metric. Recall requires regressions in its denominator, "
        "including within each subtype or CWE. Precision requires selected tests. Whole-curve AUC integrates recall over budget fraction "
        "by the trapezoidal rule. Budget@80% is the first tested prefix reaching at least 80% recall. Both summaries require regressions.",
        "",
    ]
    return "\n".join(lines)
