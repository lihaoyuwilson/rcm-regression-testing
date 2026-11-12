"""Self-contained Plotly views and CPU-only Matplotlib PNG exports."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .artifacts import STRATEGIES
from .analysis import TYPES

NAMES = {"replay_continuation": "Replay continuation", "full_data_continuation": "Full-data continuation", "fresh_training": "Fresh training"}
CATEGORIES = {"still_correct": ("Still correct", "#abb6c3", "circle", "."),
              "old_to_old": ("Old → wrong old", "#d65c28", "x", "x"),
              "old_to_incoming": ("Old → incoming", "#2868ac", "diamond", "D")}
METHOD_COLORS = {"rcm": "#196f69", "softmax": "#8850a3"}
HOVER = ("CVE %{customdata[0]}<br>True %{customdata[1]} → updated %{customdata[2]}"
         "<br>%{customdata[3]}<br>RCM %{customdata[4]:.5f}, rank %{customdata[6]}"
         "<br>Softmax %{customdata[5]:.5f}, rank %{customdata[7]}"
         "<br>RCM culprit %{customdata[8]}<extra></extra>")


def hover_data(df):
    return df[["cve_id", "cwe_id", "updated_prediction_cwe", "category", "rcm", "softmax_margin_risk", "rcm_rank", "softmax_rank", "predicted_culprit_cwe"]].to_numpy()


def save_html(fig, path):
    fig.write_html(path, include_plotlyjs=True, full_html=True, config={"displaylogo": False, "responsive": True})


def seed_menu(fig, trace_seeds, seeds, initial):
    buttons = [dict(label=f"Update seed {seed}", method="restyle", args=[{"visible": [s == seed for s in trace_seeds]}]) for seed in seeds]
    menus = list(fig.layout.updatemenus or [])
    menus.append(dict(buttons=buttons, active=seeds.index(initial), x=0, y=1.20, xanchor="left"))
    fig.update_layout(updatemenus=menus)


def _rank_note(row):
    if row is None:
        return "Artifacts unavailable"
    return (f"seed {int(row.seed)} · k={int(row.tests_selected)}<br>"
            f"RCM {int(row.rcm_found)} · Softmax {int(row.softmax_found)}<br>"
            f"Both {int(row.overlap_found)} · only RCM {int(row.rcm_exclusive_found)} · only Softmax {int(row.softmax_exclusive_found)}")


def rank_figure(ranked, overall, seeds, initial, output, integration=False):
    suffix = " · SYNTHETIC INTEGRATION CHECK" if integration else ""
    fig = make_subplots(rows=1, cols=3, subplot_titles=[NAMES[s] for s in STRATEGIES], horizontal_spacing=.06)
    trace_seeds = []
    for seed in seeds:
        for col, strategy in enumerate(STRATEGIES, 1):
            df = ranked.get((strategy, seed))
            row = overall.loc[(overall.strategy == strategy) & (overall.seed == seed)]
            row = row.iloc[0] if len(row) else None
            if df is not None:
                for category, (label, color, marker, _) in CATEGORIES.items():
                    points = df.loc[df.category == category]
                    fig.add_trace(go.Scattergl(x=points.rcm_percentile, y=points.softmax_percentile,
                        mode="markers", name=label, legendgroup=category, showlegend=col == 1,
                        visible=seed == initial, marker=dict(color=color, symbol=marker, size=4 if category == "still_correct" else 7,
                        opacity=.22 if category == "still_correct" else .85), customdata=hover_data(points), hovertemplate=HOVER), row=1, col=col)
                    trace_seeds.append(seed)
            fig.add_trace(go.Scatter(x=[98], y=[98], text=[_rank_note(row)], mode="text", textposition="bottom left",
                                    textfont=dict(size=10), hoverinfo="skip", showlegend=False, visible=seed == initial), row=1, col=col)
            trace_seeds.append(seed)
    # Cohort and budget are fixed across all runs, hence these shapes never move.
    first = overall.iloc[0]
    cutoff = 100 * first.tests_selected / first.eligible_tests if first.eligible_tests else 0
    for col in range(1, 4):
        fig.add_vrect(x0=0, x1=cutoff, fillcolor=METHOD_COLORS["rcm"], opacity=.08, line_width=0, row=1, col=col)
        fig.add_hrect(y0=0, y1=cutoff, fillcolor=METHOD_COLORS["softmax"], opacity=.08, line_width=0, row=1, col=col)
        fig.add_vline(x=cutoff, line_dash="dot", line_color=METHOD_COLORS["rcm"], row=1, col=col)
        fig.add_hline(y=cutoff, line_dash="dot", line_color=METHOD_COLORS["softmax"], row=1, col=col)
    fig.update_xaxes(title_text="RCM rank percentile (lower = earlier)", range=[0, 101])
    fig.update_yaxes(title_text="Softmax rank percentile", range=[0, 101])
    fig.update_layout(title=f"Frozen risk ranks · top {int(first.tests_selected)} tests per method ({cutoff:.3f}% after ceiling){suffix}",
                      height=600, width=1500, template="plotly_white", margin=dict(t=150, b=90), legend=dict(orientation="h", y=-.19))
    seed_menu(fig, trace_seeds, seeds, initial)
    save_html(fig, output / "rank_comparison.html")
    for seed in seeds:
        static, axes = plt.subplots(1, 3, figsize=(17, 5.3), sharex=True, sharey=True)
        for ax, strategy in zip(axes, STRATEGIES):
            df = ranked.get((strategy, seed))
            if df is not None:
                for category, (label, color, _, marker) in CATEGORIES.items():
                    p = df.loc[df.category == category]
                    ax.scatter(p.rcm_percentile, p.softmax_percentile, c=color, marker=marker,
                               s=7 if category == "still_correct" else 22, alpha=.23 if category == "still_correct" else .85, label=label)
            row = overall.loc[(overall.strategy == strategy) & (overall.seed == seed)]
            note = _rank_note(row.iloc[0] if len(row) else None).replace("<br>", "\n")
            ax.text(.98, .98, note, transform=ax.transAxes, va="top", ha="right", fontsize=9)
            ax.axvspan(0, cutoff, color=METHOD_COLORS["rcm"], alpha=.08)
            ax.axhspan(0, cutoff, color=METHOD_COLORS["softmax"], alpha=.08)
            ax.axvline(cutoff, ls=":", color=METHOD_COLORS["rcm"])
            ax.axhline(cutoff, ls=":", color=METHOD_COLORS["softmax"])
            ax.set(xlim=(0, 101), ylim=(0, 101), title=NAMES[strategy], xlabel="RCM rank percentile (lower = earlier)")
        axes[0].set_ylabel("Softmax rank percentile (lower = earlier)")
        handles, labels = axes[0].get_legend_handles_labels()
        static.legend(handles, labels, loc="lower center", ncol=3)
        static.suptitle(f"Frozen ranks · seed {seed} · {int(first.tests_selected)} tests/method · cutoff {cutoff:.3f}%{suffix}")
        static.tight_layout(rect=(0, .08, 1, .94))
        static.savefig(output / f"rank_comparison_seed{seed}.png", dpi=170)
        plt.close(static)
    return fig


def performance_figure(subtypes, decomposition, overall, output, integration=False):
    suffix = " · SYNTHETIC INTEGRATION CHECK" if integration else ""
    fig = make_subplots(rows=4, cols=3, subplot_titles=[NAMES[s] for s in STRATEGIES] + [""] * 9,
                        vertical_spacing=.075, horizontal_spacing=.07, shared_yaxes="rows")
    static, axes = plt.subplots(4, 3, figsize=(16, 15), sharey="row")
    row_labels = ["Old → wrong old recall (%)", "Old → incoming recall (%)", "Share of all regressions (%)", "RCM − Softmax contribution (pp)"]
    for col, strategy in enumerate(STRATEGIES, 1):
        for r, category in enumerate(TYPES, 1):
            for method, color in METHOD_COLORS.items():
                data = subtypes.loc[(subtypes.strategy == strategy) & (subtypes.subtype == category) & (subtypes.method == method)]
                x = np.arange(len(data)) + (0 if method == "rcm" else .18)
                y = data.subtype_recall.to_numpy(dtype=float) * 100
                name = method.upper() if method == "rcm" else "Softmax"
                fig.add_trace(go.Scatter(x=data.seed.astype(str), y=y, mode="markers", name=name, legendgroup=method,
                    showlegend=r == 1 and col == 1, marker=dict(color=color, size=9)), row=r, col=col)
                valid = y[np.isfinite(y)]
                mean = float(valid.mean()) if len(valid) else None
                std = float(valid.std(ddof=1)) if len(valid) > 1 else None
                fig.add_trace(go.Scatter(x=["mean ± SD"], y=[mean], error_y=dict(type="data", array=[std]),
                    mode="markers", name=name + " mean", showlegend=False, marker=dict(color=color, size=12, symbol="diamond")), row=r, col=col)
                ax = axes[r-1, col-1]
                ax.scatter(x, y, color=color, label=name)
                if mean is not None:
                    ax.errorbar([len(data) + (0 if method == "rcm" else .18)], [mean], yerr=std, fmt="D", color=color, capsize=4)
                ax.set_xticks(list(range(len(data))) + [len(data)], data.seed.astype(str).tolist() + ["mean ± SD"])
                ax.set_ylim(-3, 103)
        for category in TYPES:
            label, color, _, _ = CATEGORIES[category]
            mix = subtypes.loc[(subtypes.strategy == strategy) & (subtypes.subtype == category) & (subtypes.method == "rcm")]
            effects = decomposition.loc[(decomposition.strategy == strategy) & (decomposition.subtype == category)]
            for r, data, column, factor in ((3, mix, "subtype_share", 100), (4, effects, "weighted_difference_pp", 1)):
                y = data[column].to_numpy(dtype=float) * factor
                fig.add_trace(go.Scatter(x=data.seed.astype(str), y=y, mode="lines+markers", name=label,
                    legendgroup=category, showlegend=r == 3 and col == 1, marker=dict(color=color)), row=r, col=col)
                valid = y[np.isfinite(y)]
                mean = float(valid.mean()) if len(valid) else None
                std = float(valid.std(ddof=1)) if len(valid) > 1 else None
                fig.add_trace(go.Scatter(x=["mean ± SD"], y=[mean], error_y=dict(type="data", array=[std]),
                    mode="markers", showlegend=False, marker=dict(color=color, symbol="diamond", size=11)), row=r, col=col)
                ax = axes[r-1, col-1]
                ax.plot(np.arange(len(y)), y, "o-", color=color, label=label)
                if mean is not None:
                    ax.errorbar([len(y)], [mean], yerr=std, fmt="D", color=color, capsize=4)
                ax.set_xticks(list(range(len(y))) + [len(y)], data.seed.astype(str).tolist() + ["mean ± SD"])
        totals = overall.loc[overall.strategy == strategy]
        fig.add_trace(go.Scatter(x=totals.seed.astype(str), y=totals.recall_difference_pp, mode="markers", name="Overall paired difference",
                                showlegend=col == 1, marker=dict(color="#222", symbol="x", size=10)), row=4, col=col)
        axes[3, col-1].scatter(np.arange(len(totals)), totals.recall_difference_pp, marker="x", color="#222", label="Overall paired difference")
        axes[0, col-1].set_title(NAMES[strategy])
        axes[3, col-1].axhline(0, color="gray", lw=.8)
        for r in range(1, 5):
            fig.update_yaxes(title_text=row_labels[r-1] if col == 1 else None, row=r, col=col)
            fig.update_xaxes(type="category", title_text="Update seed / seed summary" if r == 4 else None, row=r, col=col)
            axes[r-1, 0].set_ylabel(row_labels[r-1])
        fig.add_hline(y=0, line_color="gray", row=4, col=col)
        for r in (1, 2, 3):
            fig.update_yaxes(range=[-3, 103], row=r, col=col)
    fig.update_layout(title="Detection by subtype · each method selects from ALL eligible tests first" + suffix,
                      template="plotly_white", width=1500, height=1450, margin=dict(t=100, b=140), legend=dict(orientation="h", y=-.08))
    save_html(fig, output / "detection_by_type.html")
    for r in range(4):
        axes[r, -1].legend(fontsize=8, loc="best")
    static.suptitle("Subtype detection, mixture, and paired recall decomposition\nMeans ± sample SD across update seeds; contributions averaged AFTER per-run multiplication" + suffix)
    static.tight_layout(rect=(0, .02, 1, .95))
    static.savefig(output / "detection_by_type.png", dpi=160)
    plt.close(static)
    return fig


def embedding_figure(ranked, coordinates, centroids, settings, seeds, initial, output, class_focus=None, integration=False):
    suffix = " · SYNTHETIC INTEGRATION CHECK" if integration else ""
    fig = make_subplots(rows=1, cols=3, subplot_titles=[NAMES[s] for s in STRATEGIES], horizontal_spacing=.06)
    trace_seeds, focus_values, base_opacity = [], [], []
    x = np.r_[coordinates.x, centroids.x]
    y = np.r_[coordinates.y, centroids.y]
    def limits(values):
        low, high = float(values.min()), float(values.max())
        pad = max((high - low) * .06, .01)
        return [low-pad, high+pad]
    xlim, ylim = limits(x), limits(y)
    settings["axis_limits"] = dict(x=xlim, y=ylim)
    for seed in seeds:
        for col, strategy in enumerate(STRATEGIES, 1):
            df = ranked.get((strategy, seed))
            if df is not None:
                df = df.join(coordinates.set_index("cve_id"), how="left")
                for category, (label, color, marker, _) in CATEGORIES.items():
                    p = df.loc[df.category == category]
                    opacity = .22 if category == "still_correct" else .9
                    fig.add_trace(go.Scattergl(x=p.x, y=p.y, mode="markers", name=label, legendgroup=category,
                        showlegend=col == 1, visible=seed == initial,
                        marker=dict(color=color, symbol=marker, size=4 if category == "still_correct" else 7,
                                    opacity=[opacity if class_focus is None or c == class_focus else .01 for c in p.cwe_id]),
                        customdata=hover_data(p), hovertemplate=HOVER), row=1, col=col)
                    trace_seeds.append(seed); focus_values.append(p.cwe_id.tolist()); base_opacity.append(opacity)
            for group, marker in (("old", "square"), ("incoming", "star")):
                p = centroids.loc[centroids.group == group]
                fig.add_trace(go.Scatter(x=p.x, y=p.y, mode="markers", name=group.title() + " training centroids",
                    legendgroup=group, showlegend=col == 1, visible=seed == initial,
                    marker=dict(symbol=marker, size=12 if group == "old" else 15, color="#333" if group == "old" else "#9b2571",
                    line=dict(color="white", width=1), opacity=[1 if class_focus is None or c == class_focus else .12 for c in p.cwe_id]),
                    customdata=p[["cwe_id", "group"]].to_numpy(), hovertemplate="%{customdata[0]}<br>%{customdata[1]} training centroid<extra></extra>"), row=1, col=col)
                trace_seeds.append(seed); focus_values.append(p.cwe_id.tolist()); base_opacity.append(1.)
    variance = 100 * np.array(settings["explained_variance_ratio"])
    fig.update_xaxes(title_text=f"PC1 ({variance[0]:.2f}% variance)", range=xlim)
    fig.update_yaxes(title_text=f"PC2 ({variance[1]:.2f}% variance)", range=ylim, constrain="domain")
    fig.update_xaxes(constrain="domain")
    for col in range(1, 4):
        fig.update_yaxes(scaleanchor="x" if col == 1 else f"x{col}", scaleratio=1, row=1, col=col)
    fig.update_layout(title="Projected pre-update geometry · frozen V0 CLS · shared training-only PCA" + suffix,
                      width=1500, height=700, template="plotly_white", margin=dict(t=160, b=150), legend=dict(orientation="h", y=-.22))
    seed_menu(fig, trace_seeds, seeds, initial)
    choices = [None] + centroids.cwe_id.tolist()
    buttons = [dict(label="All classes" if c is None else c, method="restyle", args=[{"marker.opacity":
               [[opacity if c is None or v == c else .01 for v in values] for values, opacity in zip(focus_values, base_opacity)]}]) for c in choices]
    menus = list(fig.layout.updatemenus)
    menus.append(dict(buttons=buttons, active=choices.index(class_focus), x=.3, y=1.20, xanchor="left"))
    fig.update_layout(updatemenus=menus)
    fig.add_annotation(x=.5, y=-.29, xref="paper", yref="paper", showarrow=False,
        text="2D distances approximate original geometry. No V0→V1 movement is shown. Similarities use original dimensions.<br>Class focus only dims points; projection and metric denominators stay fixed. Projected overlap is not causal evidence.")
    save_html(fig, output / "frozen_embedding_map.html")
    for seed in seeds:
        static, axes = plt.subplots(1, 3, figsize=(17, 6), sharex=True, sharey=True)
        for ax, strategy in zip(axes, STRATEGIES):
            df = ranked.get((strategy, seed))
            if df is not None:
                df = df.join(coordinates.set_index("cve_id"), how="left")
                if class_focus:
                    df = df.loc[df.cwe_id == class_focus]
                for category, (label, color, _, marker) in CATEGORIES.items():
                    p = df.loc[df.category == category]
                    ax.scatter(p.x, p.y, c=color, marker=marker, s=7 if category == "still_correct" else 24,
                               alpha=.22 if category == "still_correct" else .85, label=label)
            for group, marker in (("old", "s"), ("incoming", "*")):
                p = centroids.loc[centroids.group == group]
                ax.scatter(p.x, p.y, marker=marker, color="#333" if group == "old" else "#9b2571", s=45 if group == "old" else 100,
                           edgecolors="white", linewidths=.5, label=group.title() + " training centroids")
            ax.set(xlim=xlim, ylim=ylim, title=NAMES[strategy], xlabel=f"PC1 ({variance[0]:.2f}%)")
            ax.set_aspect("equal", adjustable="box")
        axes[0].set_ylabel(f"PC2 ({variance[1]:.2f}%)")
        handles, labels = axes[0].get_legend_handles_labels()
        static.legend(handles, labels, loc="lower center", ncol=5, fontsize=8)
        static.suptitle(f"Projected PRE-UPDATE geometry · update seed {seed} · shared frozen V0 training-only PCA\n2D approximation; no representation movement; projected overlap does not establish causation{suffix}")
        static.tight_layout(rect=(0, .10, 1, .89))
        static.savefig(output / f"frozen_embedding_map_seed{seed}.png", dpi=170)
        plt.close(static)
    return fig
