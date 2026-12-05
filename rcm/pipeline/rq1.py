"""RQ1: does RCM find negative flips earlier than the baselines?

Headline: the seed-42 base run (22 incoming classes, 5% replay), every method,
every metric, plus discovery curves. Robustness: the same table over update
seeds 0, 21 and 42. Supplementary: budget, ablation, mechanism and diagnosis
analyses of the seed-42 run.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from rcm.evaluation import class_flip_report

from .config import run_for
from .methods import METHODS, NAMES, stable_order
from .tables import COLORS, levels, long_rows, markdown_table, summary_rows, write_csv

SUPPLEMENTARY = {
    "budget": "rcm.workflows.analyze_regressions",
    "ablation": "rcm.workflows.experiment2_ablation",
    "mechanism": "rcm.workflows.experiment4_mechanism",
    "diagnosis": "rcm.workflows.experiment3_diagnosis",
}


def discovery_figure(path, run_data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    y, ids = run_data["flips"], run_data["ids"]
    n, m = len(y), int(y.sum())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for method, scores in run_data["scores"].items():
        if method == "incoming_similarity":
            continue
        curve = np.concatenate([[0], np.cumsum(y[stable_order(scores, ids)]) / m])
        budget = np.arange(n + 1) / n
        for ax in axes:
            ax.plot(budget, curve, color=COLORS[method], label=NAMES[method], lw=1.6)
    axes[1].set_xlim(0, .2)
    for ax, title in zip(axes, ("All tests", "First 20% of tests")):
        ax.set(xlabel="Tests run (share of V0-correct old tests)", ylabel="Negative flips found", title=title)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def culprit_summary(run_data, manifest):
    rows = run_data["rows"]
    old_count = int(manifest["old_class_count"])
    flips = run_data["flips_all"].astype(bool)
    updated = np.array([int(r["updated_prediction"]) for r in rows])
    culprit = np.array([int(r["predicted_culprit"]) for r in rows])
    into_new = flips & (updated >= old_count)
    return {"negative_flips": int(flips.sum()), "into_incoming_classes": int(into_new.sum()),
            "into_other_old_classes": int((flips & ~into_new).sum()),
            "culprit_top1_matches": int((into_new & (culprit == updated)).sum()),
            "culprit_top1_accuracy": float(np.mean(culprit[into_new] == updated[into_new])) if into_new.any() else None}


def supplementary_section(out):
    """Markdown for the budget, ablation and diagnosis analyses, from their saved outputs."""
    import csv as _csv
    sup = Path(out) / "supplementary"
    pct = lambda v: f"{100 * float(v):.1f}%"
    lines = []
    path = sup / "budget" / "budget_checkpoints.csv"
    if path.is_file():
        rows = list(_csv.DictReader(path.open()))
        lines += ["## Supplementary: recall by budget (seed 42)", "",
                  "| Budget | Tests | RCM | Softmax margin | Incoming similarity | Random |", "|---|---|---|---|---|---|"]
        lines += [f"| {r['budget_pct']}% | {r['tests_run']} | {pct(r['rcm_recall'])} | {pct(r['softmax_margin_risk_recall'])} | "
                  f"{pct(r['incoming_similarity_recall'])} | {pct(r['random_recall'])} |" for r in rows]
        lines.append("")
    path = sup / "ablation" / "ablation_comparison.csv"
    if path.is_file():
        rows = list(_csv.DictReader(path.open()))
        lines += ["## Supplementary: removing the two largest flip classes (paired bootstrap 95% CI)", "",
                  "| Condition | Flips | RCM - Softmax Recall@5% | RCM - Softmax AUROC |", "|---|---|---|---|"]
        for r in rows:
            ci = lambda k: (f" [{100 * float(r[f'delta_{k}_ci_lower']):+.1f}, {100 * float(r[f'delta_{k}_ci_upper']):+.1f}]"
                            if f"delta_{k}_ci_lower" in r else "")
            ci_auc = (f" [{float(r['delta_auroc_ci_lower']):+.3f}, {float(r['delta_auroc_ci_upper']):+.3f}]"
                      if "delta_auroc_ci_lower" in r else "")
            lines.append(f"| {r['condition'].replace('_', ' ')} | {r['negative_flips']} | "
                         f"{100 * float(r['delta_recall_at_5pct']):+.1f} pp{ci('recall_at_5pct')} | "
                         f"{float(r['delta_auroc']):+.3f}{ci_auc} |")
        lines.append("")
    path = sup / "diagnosis" / "diagnosis_summary.json"
    if path.is_file():
        d = json.loads(path.read_text())["destination_evaluation"]
        k = d["k"]
        lines += ["## Supplementary: does RCM's closest incoming class name the destination?", "",
                  f"On {d['n_incoming_destination_flips']} flips into incoming classes:", "",
                  f"| Predictor | Top-1 | Top-{k} |", "|---|---|---|",
                  f"| RCM (closest incoming centroids) | **{pct(d['rcm_top1_accuracy'])}** | **{pct(d['rcm_topk_accuracy'])}** |",
                  f"| Most frequent incoming classes in training | {pct(d['training_frequency_top1_accuracy'])} | {pct(d['training_frequency_topk_accuracy'])} |",
                  f"| Uniform random | {pct(d['uniform_random_expected_top1'])} | {pct(d['uniform_random_expected_topk'])} |", ""]
    return lines


def run(cfg, results, supplementary=True):
    out = Path(cfg["results"]) / "rq1"
    out.mkdir(parents=True, exist_ok=True)
    base = cfg["base"]
    base_dir = run_for(cfg, base["seed"], base["incoming"], base["replay_fraction"], base["strategy"]).directory
    if base_dir not in results:
        raise SystemExit(f"The base run {base_dir} has not finished yet.")
    _, headline = results[base_dir]
    rows = [{"method": k, "name": NAMES[k], **m} for k, m in headline["metrics"].items()]
    write_csv(out / "seed42_rankings.csv", rows)
    discovery_figure(out / "seed42_discovery_curves.png", headline["run"])
    manifest = json.loads((Path(cfg["data"]["prepared_dir"]) / "manifest.json").read_text())
    (out / "seed42_culprit.json").write_text(json.dumps(culprit_summary(headline["run"], manifest), indent=2) + "\n")
    data = headline["run"]
    y = np.array([int(r["true_label"]) for r in data["rows"]])
    write_csv(out / "seed42_class_flips.csv", class_flip_report(
        y, data["eligible"], data["flips_all"].astype(bool), dict(enumerate(manifest["old_cwes"]))))

    seeds = ", ".join(map(str, levels(cfg, "seed")))
    seed_rows = long_rows(results, "seed")
    for r in seed_rows:
        r["all_seeds"] = seeds
    seed_summary = summary_rows(seed_rows, "all_seeds", [seeds])
    write_csv(out / "seeds_per_run.csv", seed_rows)
    write_csv(out / "seeds_summary.csv", seed_summary)

    text = ["# RQ1: flip prioritization", "", "## Seed 42 (22 incoming classes, 5% replay)", "",
            markdown_table([{**r, "run": "seed 42", "flip_rate": r["flip_rate"]} for r in rows], "run"), "",
            f"## Update seeds {seeds} (mean ± SD)", "",
            markdown_table(seed_summary, "all_seeds"), ""]
    (out / "README.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))

    if supplementary:
        for name, module in SUPPLEMENTARY.items():
            print(f"\n--- supplementary: {name}")
            args = ["--regressions", base_dir / "old_test_regressions.csv", "--output-dir", out / "supplementary" / name]
            if name == "diagnosis":
                args += ["--data-dir", cfg["data"]["prepared_dir"],
                         "--old-model-dir", Path(cfg["outputs"]) / f"old_cwe_seed{cfg['v0']['seed']}" / "best_model",
                         "--max-length", cfg["training"]["max_length"]]
            else:
                args += ["--manifest", Path(cfg["data"]["prepared_dir"]) / "manifest.json"]
            subprocess.run([sys.executable, "-m", module, *map(str, args)], check=True)
    extra = supplementary_section(out)
    if extra:
        (out / "README.md").write_text("\n".join(text + extra) + "\n")
        print("\n".join(extra))
