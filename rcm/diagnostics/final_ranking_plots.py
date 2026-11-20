"""Readable PNG and offline Plotly views of the final ranking tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .final_ranking_inputs import COUNTS, FULL, FRESH, REPLAY
from .final_ranking_metrics import CHALLENGER, GROUP, HYBRID_PAIRS, PRIMARY, PRIMARY_BUDGET
from .final_ranking_report import key_label
from .ranking_variants import MAIN_METHODS
from .variant_plots import COLORS, LABELS, plt, save_figure

PANELS = [*((count, REPLAY) for count in COUNTS), (22, FULL), (22, FRESH)]
PANEL_TITLES = [key_label(*panel) for panel in PANELS]
MAIN = (*MAIN_METHODS, "random")
PAIR_NAMES = ("Original hybrid − Softmax", "Expanded hybrid − original hybrid", "Expanded hybrid − Softmax")
ABLATION_PAIRS = (("rcm2", "incoming_only"), ("rcm3", "max_competitor_only"), ("rcm3", "old_margin"), ("rcm3", "rcm2"))
ABLATION_NAMES = ("Subtract B from A", "Subtract B from max(A, C)", "Expanded RCM − old margin", "Expanded RCM − original RCM")
PAIR_COLORS = ("#0072B2", "#AC4100", "#087B5D", "#8A4494")


def panel_figures():
    static, axes = plt.subplots(2, 3, figsize=(15, 8.1), layout="constrained", sharey="all")
    interactive = make_subplots(rows=2, cols=3, subplot_titles=PANEL_TITLES, shared_yaxes="all",
                                horizontal_spacing=0.065, vertical_spacing=0.16)
    for axis, title in zip(axes.flat, PANEL_TITLES):
        axis.set_title(title, fontsize=10)
        axis.grid(alpha=0.22)
    return static, list(axes.flat), interactive


def panel_data(data, count, strategy):
    return data.loc[(data.incoming_count == count) & (data.strategy == strategy)]


def legend(static, handles, labels, columns=3):
    static.legend(handles, labels, loc="outside lower center", ncol=columns, fontsize=9, frameon=False)


def curve_plot(data, named, metric, ylabel, max_pct, output, name, title):
    static, axes, interactive = panel_figures()
    handles = {}
    factor = 100 if metric.endswith("recall") else 1
    actual = named.drop_duplicates("budget_pct").set_index("budget_pct").actual_budget_pct
    cutoff = actual.loc[PRIMARY_BUDGET]
    recall_limits = None
    if factor == 100:
        visible = data.loc[data.actual_budget_pct <= max_pct, metric].max()
        ceiling = max(10, min(102, 110 * visible)) if pd.notna(visible) else 100
        recall_limits = [0, ceiling]
    for index, (axis, (count, strategy)) in enumerate(zip(axes, PANELS)):
        row, col = index // 3 + 1, index % 3 + 1
        block = panel_data(data, count, strategy)
        for method in MAIN:
            group = block.loc[block.method == method]
            means = group.groupby(["tests_selected", "actual_budget_pct"], sort=True)[metric].mean().reset_index()
            # Preserve the next grid point outside the early viewport to finish the clipped segment.
            if max_pct < 100:
                end = np.searchsorted(means.actual_budget_pct, max_pct, side="right") + 1
                means = means.iloc[:end]
            x = means.actual_budget_pct.to_numpy()
            y = means[metric].to_numpy() * factor
            k = means.tests_selected.to_numpy()
            dashed = method == "random"
            color = COLORS[method]
            line, = axis.plot(x, y, color=color, lw=1.9, ls="--" if dashed else "-")
            interactive.add_trace(go.Scatter(
                x=x, y=y, customdata=k, mode="lines", line=dict(color=color, dash="dash" if dashed else "solid"),
                name=LABELS[method], legendgroup=method, showlegend=index == 0,
                hovertemplate="%{x:.4f}% (%{customdata} tests)<br>Seed mean %{y:.3g}<extra>%{fullData.name}</extra>",
            ), row=row, col=col)
            handles.setdefault(method, line)
        if 0 < cutoff <= max_pct:
            axis.axvline(cutoff, color="#545454", ls=":", lw=0.9)
            interactive.add_vline(x=cutoff, line_dash="dot", line_color="#545454", row=row, col=col)
            if index == 0:
                axis.annotate(f"Named 5% = {cutoff:.3f}%", xy=(cutoff, 0.98), xycoords=("data", "axes fraction"),
                              xytext=(4, 0), textcoords="offset points", va="top", fontsize=8)
        axis.set(xlim=(0, max_pct), ylim=recall_limits)
        if col == 1:
            axis.set_ylabel(ylabel)
        if row == 2:
            axis.set_xlabel("Eligible tests selected (%)")
        interactive.update_xaxes(range=[0, max_pct], title_text="Eligible tests selected (%)" if row == 2 else None,
                                 row=row, col=col)
        interactive.update_yaxes(title_text=ylabel if col == 1 else None, rangemode="tozero",
                                 range=recall_limits, row=row, col=col)
    legend(static, handles.values(), [LABELS[method] for method in handles])
    save_figure(static, interactive, output, name, title, 800)


def sweep_plot(named, output, title):
    data = named.loc[(named.strategy == REPLAY) & (named.budget_pct == PRIMARY_BUDGET)]
    actual = data.actual_budget_pct.iat[0]
    k = int(data.tests_selected.iat[0])
    title += f" · {k:,} tests ({actual:.3f}%)"
    static, axis = plt.subplots(figsize=(10, 5.3), layout="constrained")
    interactive = go.Figure()
    handles = []
    for offset, method in zip(np.linspace(-0.34, 0.34, len(MAIN)), MAIN):
        group = data.loc[data.method == method]
        color = COLORS[method]
        seed_markers = zip(group.groupby("seed"), (-0.045, 0, 0.045), ("o", "s", "^"), ("circle", "square", "triangle-up"))
        for (seed, points), jitter, marker, symbol in seed_markers:
            x = points.incoming_count + offset + jitter
            axis.scatter(x, 100 * points.regression_recall, color=color, alpha=0.42, s=20, marker=marker)
            interactive.add_trace(go.Scatter(x=x, y=100 * points.regression_recall, mode="markers",
                                             customdata=points.incoming_count, marker=dict(color=color, opacity=0.48, symbol=symbol),
                                             name=f"{LABELS[method]} · seed {seed}", legendgroup=method, showlegend=False,
                                             hovertemplate="c%{customdata}<br>%{y:.2f}%<extra>%{fullData.name}</extra>"))
        mean = group.groupby("incoming_count").regression_recall.agg(["mean", "std", "count"])
        x, y, sd = mean.index.to_numpy() + offset, 100 * mean["mean"], 100 * mean["std"]
        line = axis.errorbar(x, y, yerr=sd, color=color, marker="D", ms=4, capsize=3, lw=1.5)
        handles.append(line)
        interactive.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", error_y=dict(type="data", array=sd),
                                         customdata=mean[["count"]], marker=dict(color=color, symbol="diamond"),
                                         name=LABELS[method], legendgroup=method, line=dict(color=color),
                                         hovertemplate="Mean %{y:.2f}% · %{customdata[0]} defined<extra>%{fullData.name}</extra>"))
    axis.set(xlabel="Incoming class count", ylabel="Recall at named 5% (%)", xticks=COUNTS)
    axis.grid(alpha=0.22)
    axis.text(0.02, 0.98, "Seeds 43 (circle), 44 (square), 45 (triangle). Diamonds show means with sample SD.",
              transform=axis.transAxes, va="top", fontsize=9)
    interactive.update_xaxes(tickvals=COUNTS, title="Incoming class count")
    interactive.update_yaxes(title="Recall at named 5% (%)")
    legend(static, handles, [LABELS[method] for method in MAIN])
    save_figure(static, interactive, output, "replay_sweep_recall_at_5", title, 575)


def hybrid_plot(pairs, output, title):
    data = pairs.loc[pairs.budget_pct == PRIMARY_BUDGET]
    title += f" · {int(data.tests_selected.iat[0]):,} tests ({data.actual_budget_pct.iat[0]:.3f}%)"
    static, axes, interactive = panel_figures()
    handles = {}
    hybrid = data.loc[[tuple(pair) in HYBRID_PAIRS for pair in data[["proposed", "comparator"]].to_numpy()]]
    max_events = int(hybrid[["gained", "lost"]].max().max())
    limit = max(1, 1.10 * max_events)
    for index, (axis, (count, strategy)) in enumerate(zip(axes, PANELS)):
        row, col = index // 3 + 1, index % 3 + 1
        block = panel_data(data, count, strategy)
        for y, ((proposed, comparator), label) in enumerate(zip(HYBRID_PAIRS, PAIR_NAMES)):
            group = block.loc[(block.proposed == proposed) & (block.comparator == comparator)]
            for event, sign, color in (("gained", 1, "#087B5D"), ("lost", -1, "#B42351")):
                values = sign * group[event].to_numpy()
                locations = y + sign * 0.16 + np.linspace(-0.07, 0.07, len(group))
                axis.scatter(values, locations, color=color, alpha=0.55, s=17)
                mean, = axis.plot(values.mean(), y + sign * 0.16, marker="D", ms=5, color=color)
                interactive.add_trace(go.Scatter(
                    x=values, y=locations, mode="markers", customdata=group.seed, marker=dict(color=color, opacity=0.55),
                    name=event.capitalize(), legendgroup=event, showlegend=False, text=[label] * len(values),
                    hovertemplate="%{text}<br>Seed %{customdata}<br>%{x:+d}<extra>%{fullData.name}</extra>",
                ), row=row, col=col)
                interactive.add_trace(go.Scatter(
                    x=[values.mean()], y=[y + sign * 0.16], mode="markers", marker=dict(color=color, symbol="diamond"),
                    name=event.capitalize(), legendgroup=event, showlegend=index == 0 and y == 0,
                    hovertemplate=label + "<br>Seed mean %{x:+.2f}<extra>%{fullData.name}</extra>",
                ), row=row, col=col)
                handles.setdefault(event, mean)
        axis.axvline(0, color="#545454", lw=0.9)
        axis.set(xlim=(-limit, limit), yticks=range(len(PAIR_NAMES)), yticklabels=PAIR_NAMES, ylim=(len(PAIR_NAMES) - 0.5, -0.5))
        if row == 2:
            axis.set_xlabel("Exclusive regressions (losses shown negative)")
        interactive.add_vline(x=0, line_color="#545454", row=row, col=col)
        interactive.update_xaxes(range=[-limit, limit], title_text="Exclusive regressions" if row == 2 else None, row=row, col=col)
        interactive.update_yaxes(tickvals=list(range(len(PAIR_NAMES))), ticktext=PAIR_NAMES,
                                 range=[len(PAIR_NAMES) - 0.5, -0.5], showticklabels=col == 1, row=row, col=col)
    legend(static, handles.values(), ["Mean gained", "Mean lost"], columns=2)
    save_figure(static, interactive, output, "paired_hybrid_gains_losses_at_5", title, 735)


def agreement_plot(agreement, output, title):
    data = agreement.loc[agreement.budget_pct == PRIMARY_BUDGET].sort_values("incoming_count")
    x = data.incoming_count.to_numpy()
    static, (left, right) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    interactive = make_subplots(rows=1, cols=2, subplot_titles=("Expanded maximum", "Expanded RCM vs. old margin"))
    bottom = np.zeros(len(x))
    for source, color in zip(("A", "C", "tie"), PAIR_COLORS):
        values = np.divide(100 * data[f"{source}_count"].to_numpy(), data.eligible_tests.to_numpy(),
                           out=np.full(len(x), np.nan), where=data.eligible_tests.to_numpy() > 0)
        left.bar(x, values, bottom=bottom, label=source, color=color, width=0.9)
        bottom += values
        interactive.add_trace(go.Bar(x=x, y=values, name=source, marker_color=color), row=1, col=1)
    for (field, label), color in zip(
        (("exact_equal_share", "Exact score equality"), ("identical_rank_share", "Same rank"),
         ("spearman_rank", "Spearman rank correlation"), ("selected_set_jaccard", "Jaccard at named 5%")), PAIR_COLORS
    ):
        y = data[field].astype(float)
        right.plot(x, y, marker="o", label=label, color=color)
        interactive.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=label, line=dict(color=color),
                                         customdata=data.actual_budget_pct,
                                         hovertemplate="c%{x} · %{y:.3f}<br>Named cutoff %{customdata:.4f}%<extra>%{fullData.name}</extra>"),
                              row=1, col=2)
    for index, (axis, subtitle, ylabel) in enumerate(((left, "Expanded maximum", "Eligible examples (%)"),
                                                       (right, "Expanded RCM vs. old margin", "Agreement")), 1):
        axis.set(title=subtitle, xticks=COUNTS, xlabel="Incoming class count", ylabel=ylabel)
        axis.grid(axis="y", alpha=0.22)
        axis.legend(fontsize=8, loc="best")
        interactive.update_xaxes(tickvals=COUNTS, title_text="Incoming class count", row=1, col=index)
        interactive.update_yaxes(title_text=ylabel, row=1, col=index)
    interactive.update_layout(barmode="stack")
    save_figure(static, interactive, output, "old_margin_agreement_and_dominance", title, 540)


def ablation_plot(data, output, title):
    static, axes, interactive = panel_figures()
    handles = {}
    for index, (axis, (count, strategy)) in enumerate(zip(axes, PANELS)):
        row, col = index // 3 + 1, index % 3 + 1
        block = panel_data(data, count, strategy)
        for (proposed, comparator), label, color in zip(ABLATION_PAIRS, ABLATION_NAMES, PAIR_COLORS):
            group = block.loc[(block.proposed == proposed) & (block.comparator == comparator)]
            means = group.groupby(["budget_pct", "actual_budget_pct"], sort=True).recall_difference_pp.mean().reset_index()
            x = np.arange(len(means))
            line, = axis.plot(x, means.recall_difference_pp, marker="o", ms=4, color=color)
            interactive.add_trace(go.Scatter(
                x=x, y=means.recall_difference_pp, mode="lines+markers", name=label, legendgroup=label, showlegend=index == 0,
                customdata=means[["budget_pct", "actual_budget_pct"]], line=dict(color=color),
                hovertemplate="Named %{customdata[0]}% · actual %{customdata[1]:.4f}%<br>%{y:+.2f} pp<extra>%{fullData.name}</extra>",
            ), row=row, col=col)
            handles.setdefault(label, line)
        axis.axhline(0, color="#545454", lw=0.9)
        axis.set(xticks=x, xticklabels=means.budget_pct.astype(str))
        if row == 2:
            axis.set_xlabel("Named testing budget (%)")
        if col == 1:
            axis.set_ylabel("Mean recall difference (pp)")
        interactive.add_hline(y=0, line_color="#545454", row=row, col=col)
        interactive.update_xaxes(tickvals=x, ticktext=means.budget_pct, row=row, col=col,
                                 title_text="Named budget (%)" if row == 2 else None)
        interactive.update_yaxes(title_text="Difference (pp)" if col == 1 else None, row=row, col=col)
    legend(static, handles.values(), handles.keys(), columns=2)
    save_figure(static, interactive, output, "diagnostic_ablations", title, 760)


def cwe_plot(data, output, title):
    selected = data.loc[(data.proposed == CHALLENGER) & (data.comparator == PRIMARY) & (data.budget_pct == PRIMARY_BUDGET)]
    cwes = sorted(selected.cwe_id.unique(), key=lambda c: (int(c[4:]) if c[4:].isdigit() else float("inf"), c))
    means = selected.groupby([*GROUP, "cwe_id"])[["gained", "lost"]].mean()
    static, axes = plt.subplots(2, 1, figsize=(max(12, 0.43 * len(cwes) + 3), 7.7), layout="constrained")
    interactive = make_subplots(rows=2, cols=1, subplot_titles=("Gained", "Lost"), vertical_spacing=0.17)
    vmax = max(1, means.max().max())
    for row, (axis, event) in enumerate(zip(axes, ("gained", "lost")), 1):
        z = np.array([[means.loc[(count, strategy, cwe), event] for cwe in cwes] for count, strategy in PANELS])
        heat = axis.imshow(z, aspect="auto", cmap="Blues", vmin=0, vmax=vmax)
        axis.set(title=event.capitalize(), yticks=np.arange(len(PANELS)), yticklabels=PANEL_TITLES)
        axis.set_xticks(np.arange(len(cwes)), cwes, rotation=55, ha="right", fontsize=8)
        interactive.add_trace(go.Heatmap(z=z, x=cwes, y=PANEL_TITLES, coloraxis="coloraxis",
                                         hovertemplate="%{y}<br>%{x}<br>Mean %{z:.2f}<extra></extra>"), row=row, col=1)
        interactive.update_yaxes(autorange="reversed", automargin=True, row=row, col=1)
        interactive.update_xaxes(tickangle=-55, row=row, col=1)
    static.colorbar(heat, ax=axes, label="Mean regressions per seed", shrink=0.8)
    interactive.update_layout(coloraxis=dict(colorscale="Blues", cmin=0, cmax=vmax, colorbar=dict(title="Mean per seed")))
    save_figure(static, interactive, output, "per_cwe_gain_loss_at_5", title, 830)


def save_figures(tables, output, synthetic):
    prefix = "Synthetic fixture · " if synthetic else ""
    named = tables["named_budgets"]
    metrics = ("regression_recall", "regressions_found", "old_to_old_found", "old_to_incoming_found")
    fields = [*GROUP, "tests_selected", "actual_budget_pct", *metrics]
    data = pd.concat([tables["discovery_curves"][[*fields, "method"]].loc[lambda t: t.method.isin(MAIN_METHODS)],
                      tables["random_reference"][fields].assign(method="random")], ignore_index=True)
    for metric, label, slug in (
        ("regression_recall", "Regression recall (%)", "regression_recall"),
        ("regressions_found", "Regressions found", "cumulative_findings"),
        ("old_to_old_found", "Old → old findings", "old_to_old_discovery"),
        ("old_to_incoming_found", "Old → incoming findings", "old_to_incoming_discovery"),
    ):
        title = prefix + label + " · seed means"
        curve_plot(data, named, metric, label, 100, output, slug, title)
        if metric in metrics[:2]:
            curve_plot(data, named, metric, label, 10, output, slug + "_early", title + " · first 10%")
    sweep_plot(named, output, prefix + "Replay sweep · Recall@5%")
    hybrid_plot(tables["comparisons"], output, prefix + "Paired hybrid gains and losses at named 5%")
    agreement_plot(tables["old_margin_agreement"], output, prefix + "Old-margin agreement and A/C dominance")
    ablation_plot(tables["comparisons"], output, prefix + "Diagnostic ablations · paired seed means")
    cwe_plot(tables["per_cwe_comparisons"], output, prefix + "Expanded hybrid vs. original hybrid · true-CWE changes at 5%")
