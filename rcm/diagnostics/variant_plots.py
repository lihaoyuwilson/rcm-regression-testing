"""Static and offline interactive views of the same full-resolution tables."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .ranking_variants import MAIN_METHODS
from .variant_evaluation import COMPARISONS, budget_size

LABELS = {
    "rcm2": "Original RCM", "softmax": "Softmax", "rcm3": "Expanded RCM",
    "rcm2_softmax": "Original RCM + Softmax", "rcm3_softmax": "Expanded RCM + Softmax",
    "old_margin": "Old margin (C−B)", "incoming_only": "Incoming only (A)",
    "max_competitor_only": "Max competitor only", "random": "Expected random",
}
COLORS = {
    "rcm2": "#0072B2", "softmax": "#AC4100", "rcm3": "#087B5D",
    "rcm2_softmax": "#8A4494", "rcm3_softmax": "#B42351", "old_margin": "#776320",
    "incoming_only": "#567B9C", "max_competitor_only": "#4D6B36", "random": "#696969",
}
STRATEGY_LABELS = {
    "replay_continuation": "Replay continuation", "full_data_continuation": "Full-data continuation",
    "fresh_training": "Fresh training",
}
PAIR_LABELS = [f"{LABELS[a]} vs. {LABELS[b]}" for a, b in COMPARISONS]
SHORT_PAIRS = (
    "Expanded vs. Original", "Expanded vs. Old margin", "Expanded + SM vs. Original + SM",
    "Expanded + SM vs. Softmax", "Expanded + SM vs. Expanded", "Original vs. Incoming only",
    "Expanded vs. Max competitor only",
)


def save_figure(static, interactive, output, name, title, height):
    static.suptitle(title, fontsize=16, fontweight="semibold")
    static.savefig(output / f"{name}.png", dpi=145, bbox_inches="tight", facecolor="white")
    plt.close(static)
    interactive.update_layout(
        title_text=title, template="plotly_white", height=height,
        margin=dict(t=110, b=70), legend=dict(orientation="h", y=1.04, yanchor="bottom"),
    )
    interactive.write_html(output / f"{name}.html", include_plotlyjs=True, full_html=True)


def curve_figure(curves, random, config, output, name, title, rows, *, max_pct=100, checkpoint=None):
    strategies = list(config.strategies)
    labels = [STRATEGY_LABELS[s] for s in strategies] if len(rows) == 1 else [
        f"{STRATEGY_LABELS[s]} · {row[1]}" for row in rows for s in strategies
    ]
    interactive = make_subplots(rows=len(rows), cols=len(strategies), subplot_titles=labels,
                                horizontal_spacing=0.055, vertical_spacing=0.13, shared_yaxes="rows")
    static, axes = plt.subplots(len(rows), len(strategies), squeeze=False, sharey="row",
                               layout="constrained", figsize=(15, 2.95 * len(rows) + 1.35))
    legend = {}
    for row_no, (field, ylabel, methods) in enumerate(rows, start=1):
        percent = field.endswith("recall")
        scale = 100 if percent else 1
        for col_no, strategy in enumerate(strategies, start=1):
            axis = axes[row_no - 1, col_no - 1]
            label = labels[(row_no - 1) * len(strategies) + col_no - 1]
            axis.set_title(label, fontsize=9)
            axis.set(xlim=(0, max_pct), xlabel="Eligible tests selected (%)")
            axis.grid(alpha=0.24)
            if col_no == 1:
                axis.set_ylabel(ylabel + (" (%)" if percent else ""))
            for method in methods:
                if method == "random":
                    data = random.loc[random.strategy == strategy]
                else:
                    data = curves.loc[(curves.method == method) & (curves.strategy == strategy)]
                data = data.loc[data.actual_budget_pct <= max_pct]
                color = COLORS[method]
                for seed, group in data.groupby("seed", sort=False):
                    x, y = group.actual_budget_pct.to_numpy(), scale * group[field].to_numpy()
                    axis.plot(x, y, color=color, alpha=0.25, lw=0.65)
                    interactive.add_trace(go.Scatter(
                        x=x, y=y, mode="lines", line=dict(color=color, width=1), opacity=0.26,
                        name=f"{LABELS[method]} · seed {seed}", legendgroup=method, showlegend=False,
                        hovertemplate="%{x:.3f}% selected<br>%{y:.3g}<extra>%{fullData.name}</extra>",
                    ), row=row_no, col=col_no)
                mean = data.groupby("actual_budget_pct", sort=True)[field].mean()
                x, y = mean.index.to_numpy(), scale * mean.to_numpy()
                line, = axis.plot(x, y, color=color, lw=2, ls="--" if method == "random" else "-")
                interactive.add_trace(go.Scatter(
                    x=x, y=y, mode="lines", line=dict(color=color, width=2.7, dash="dash" if method == "random" else "solid"),
                    name=LABELS[method], legendgroup=method, showlegend=method not in legend,
                    hovertemplate="%{x:.3f}% selected<br>Mean %{y:.3g}<extra>%{fullData.name}</extra>",
                ), row=row_no, col=col_no)
                legend.setdefault(method, line)
            if checkpoint is not None and 0 < checkpoint <= max_pct:
                axis.axvline(checkpoint, color="#595959", ls=":", lw=1)
                if col_no == 1:
                    axis.annotate("Named 5%", xy=(checkpoint, 0.98), xycoords=("data", "axes fraction"),
                                  xytext=(4, 0), textcoords="offset points", va="top", fontsize=8)
                interactive.add_vline(x=checkpoint, line_dash="dot", line_color="#595959",
                                      row=row_no, col=col_no, annotation_text="Named 5%" if col_no == 1 else None)
            interactive.update_xaxes(range=[0, max_pct], title_text="Eligible tests selected (%)", row=row_no, col=col_no)
            interactive.update_yaxes(title_text=(ylabel + (" (%)" if percent else "")) if col_no == 1 else None,
                                     rangemode="tozero", row=row_no, col=col_no)
    static.legend(legend.values(), [LABELS[m] for m in legend], loc="outside lower center",
                  ncol=min(len(legend), 6), frameon=False, fontsize=9)
    save_figure(static, interactive, output, name, title, max(500, 300 * len(rows) + 190))


def paired_figure(data, config, output, title):
    metric = "recall_difference_pp"
    interactive = make_subplots(rows=1, cols=len(config.strategies),
                                subplot_titles=[STRATEGY_LABELS[s] for s in config.strategies],
                                shared_yaxes=True, horizontal_spacing=0.055)
    static, axes = plt.subplots(1, len(config.strategies), figsize=(16, 5.6), sharex=True, sharey=True,
                               layout="constrained")
    positions = np.arange(len(COMPARISONS))
    delta = data[metric].abs().max()
    limit = max(2.0, 1.15 * delta) if np.isfinite(delta) else 2.0
    seed_count = len(config.update_seeds)
    offsets = np.r_[np.linspace(-0.30, -0.13, (seed_count + 1) // 2), np.linspace(0.13, 0.30, seed_count // 2)]
    seed_colors = ("#3377A5", "#926344", "#5F753F")
    for i, (strategy, axis) in enumerate(zip(config.strategies, axes), start=1):
        axis.set_title(STRATEGY_LABELS[strategy], fontsize=11)
        axis.set(xlabel="Recall difference (pp)", xlim=(-limit, limit), yticks=positions, yticklabels=SHORT_PAIRS)
        axis.axvline(0, color="#595959", linewidth=1)
        axis.grid(axis="y", alpha=0.2)
        subset = data.loc[data.strategy == strategy].set_index(["proposed", "comparator", "seed"])
        values = np.array([[subset.loc[(a, b, seed), metric] for a, b in COMPARISONS] for seed in config.update_seeds])
        counts = np.isfinite(values).sum(axis=0)
        means = np.divide(np.nansum(values, axis=0), counts, out=np.full(len(COMPARISONS), np.nan), where=counts > 0)
        for j, (seed, points, offset) in enumerate(zip(config.update_seeds, values, offsets)):
            color = seed_colors[j % len(seed_colors)]
            axis.scatter(points, positions + offset, color=color, alpha=0.75, label=f"Seed {seed}")
            interactive.add_trace(go.Scatter(x=points, y=positions + offset, mode="markers", name=f"Seed {seed}",
                                             marker=dict(color=color, opacity=0.75),
                                             text=PAIR_LABELS, legendgroup=f"seed{seed}", showlegend=i == 1,
                                             hovertemplate="%{text}<br>%{x:+.3g} pp<extra>%{fullData.name}</extra>"),
                                  row=1, col=i)
        axis.scatter(means, positions, color="#102F4D", marker="D", s=40, label="Seed mean", zorder=4)
        interactive.add_trace(go.Scatter(x=means, y=positions, mode="markers", name="Seed mean",
                                         marker=dict(color="#102F4D", symbol="diamond", size=9), text=PAIR_LABELS,
                                         legendgroup="mean", showlegend=i == 1,
                                         hovertemplate="%{text}<br>%{x:+.3g} pp<extra>Seed mean</extra>"), row=1, col=i)
        interactive.add_vline(x=0, line_color="#595959", row=1, col=i)
        interactive.update_xaxes(range=[-limit, limit], title_text="Recall difference (pp)", row=1, col=i)
        interactive.update_yaxes(tickmode="array", tickvals=positions, ticktext=SHORT_PAIRS, range=[len(positions) - 0.5, -0.5], automargin=True,
                                 row=1, col=i)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    static.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False)
    save_figure(static, interactive, output, "primary_paired_differences", title, 580)


def cwe_figure(data, config, output, title):
    cwes = sorted(data.cwe_id.unique(), key=lambda name: (int(name[4:]) if name[4:].isdigit() else float("inf"), name))
    rows = len(config.strategies)
    titles = [f"{STRATEGY_LABELS[s]} · {event}" for s in config.strategies for event in ("Gained", "Lost")]
    interactive = make_subplots(rows=rows, cols=2, subplot_titles=titles, vertical_spacing=0.12, horizontal_spacing=0.11)
    static, axes = plt.subplots(rows, 2, figsize=(max(16, len(cwes) * 0.73), 3.15 * rows + 0.7), layout="constrained")
    means = data.groupby(["strategy", "proposed", "comparator", "cwe_id"])[["gained", "lost"]].mean()
    vmax = max(1, float(means.max().max()))
    for row, strategy in enumerate(config.strategies, start=1):
        for col, event in enumerate(("gained", "lost"), start=1):
            axis = axes[row - 1, col - 1]
            values = np.array([[means.loc[(strategy, a, b, cwe), event] for cwe in cwes] for a, b in COMPARISONS])
            heat = axis.imshow(values, aspect="auto", cmap="Blues", vmin=0, vmax=vmax)
            axis.set_title(titles[(row - 1) * 2 + col - 1], fontsize=10)
            axis.set_xticks(np.arange(len(cwes)), cwes, rotation=55, ha="right", fontsize=8)
            if col == 1:
                axis.set_yticks(np.arange(len(COMPARISONS)), SHORT_PAIRS, fontsize=8)
            else:
                axis.set_yticks([])
            interactive.add_trace(go.Heatmap(
                z=values, x=cwes, y=list(SHORT_PAIRS), coloraxis="coloraxis",
                hovertemplate="%{x}<br>%{y}<br>Mean " + event + " %{z:.2f}<extra></extra>",
            ), row=row, col=col)
            interactive.update_yaxes(autorange="reversed", showticklabels=col == 1, automargin=True, row=row, col=col)
            interactive.update_xaxes(tickangle=-55, row=row, col=col)
    static.colorbar(heat, ax=axes.ravel(), label="Mean regressions per seed", shrink=0.75)
    interactive.update_layout(coloraxis=dict(colorscale="Blues", cmin=0, cmax=vmax,
                                             colorbar=dict(title="Mean regressions<br>per seed")))
    save_figure(static, interactive, output, "per_cwe_gain_loss", title, 990)


def save_figures(tables, output, config, n):
    curves, random = tables["discovery_curves"], tables["random_reference"]
    main = (*MAIN_METHODS, "random")
    prefix = "Synthetic fixture · " if config.allow_synthetic_fixture else ""
    checkpoint = 100 * budget_size(n, config.primary_budget_pct) / n if n else 0
    for name, title, field, ylabel in (
        ("cumulative_discovery", "Cumulative regressions found", "regressions_found", "Regressions found"),
        ("regression_recall", "Regression recall", "regression_recall", "Regression recall"),
    ):
        row = [(field, ylabel, main)]
        curve_figure(curves, random, config, output, name, prefix + title, row)
        curve_figure(curves, random, config, output, f"{name}_early", f"{prefix}{title} · first 10%", row,
                     max_pct=10, checkpoint=checkpoint)
    curve_figure(curves, random, config, output, "subtype_discovery", prefix + "Subtype discovery from full-cohort rankings",
                 [("old_to_old_found", "Old → old", main), ("old_to_incoming_found", "Old → incoming", main)])
    ablations = [("regression_recall", label, (a, b)) for (a, b), label in [
        (("rcm2", "incoming_only"), "Original vs. Incoming only"),
        (("rcm3", "max_competitor_only"), "Expanded vs. Max competitor only"),
        (("rcm3", "old_margin"), "Expanded vs. Old margin"),
    ]]
    curve_figure(curves, random, config, output, "diagnostic_ablations", prefix + "Diagnostic ablations · regression recall",
                 ablations)
    paired_figure(tables["comparisons"].loc[lambda t: t.budget_pct == config.primary_budget_pct], config, output,
                  prefix + f"Paired recall differences · {config.primary_budget_pct}% budget")
    cwe_figure(tables["per_cwe_comparisons"].loc[lambda t: t.budget_pct == config.primary_budget_pct], config, output,
               prefix + f"Per-CWE regression gains and losses · {config.primary_budget_pct}% budget")
