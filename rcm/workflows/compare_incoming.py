"""Compare completed incoming-class candidates against the full update."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from rcm.evaluation import ranking_metrics
from rcm.scoring import negative_flip_labels

METHODS = {
    "RCM": "rcm",
    "Softmax margin": "softmax_margin_risk",
    "Incoming similarity": "incoming_similarity",
    "Random": None,
}
METRICS = {
    "auroc": "AUROC",
    "recall_at_5pct": "Recall at 5% test budget",
    "budget_for_80pct_flip_recall": "Test budget for 80% recall",
}


def read_candidate(update, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = json.loads((update / "run_config.json").read_text(encoding="utf-8"))
    with (update / "old_test_regressions.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    ids = [r["cve_id"] for r in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"{update}: expected unique CVE IDs.")
    y, old, updated, saved_correct, saved_flips = (
        np.array([int(r[field]) for r in rows]) for field in
        ("true_label", "old_prediction", "updated_prediction", "old_correct", "negative_flip")
    )
    eligible = y == old
    flips = negative_flip_labels(y, old, updated)
    if not np.array_equal(eligible, saved_correct) or not np.array_equal(flips, saved_flips):
        raise ValueError(f"{update}: saved correctness or flips disagree with predictions.")
    cohort = {r["cve_id"]: (r["true_label"], r["old_prediction"], r["softmax_margin_risk"])
              for r in rows}
    labels = flips[eligible]
    random_scores = dict(zip(sorted(r["cve_id"] for r in rows if r["old_correct"] == "1"),
                             np.random.default_rng(3407).random(int(eligible.sum()))))
    scores = {
        name: (np.array([float(r[field]) for r in rows])[eligible] if field else
               np.array([random_scores[r["cve_id"]] for r in rows if r["old_correct"] == "1"]))
        for name, field in METHODS.items()
    }
    metrics = {name: ranking_metrics(labels, score) if labels.any() else
               dict.fromkeys(METRICS) for name, score in scores.items()}
    return manifest, config, cohort, float(scores["RCM"].mean()), int(labels.sum()), metrics


def plot(output, changes, metrics, tau):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    ax = axes[0, 0]
    for row in changes:
        full = row["reference"]
        x, y = row["mean_rcm"], row["flip_rate"]
        ax.scatter(x, y, marker="D" if full else "o", color="0.35" if full else "#0072B2")
        ax.annotate(row["label"], (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Mean pre-update RCM", ylabel="Negative flip rate",
           title=f"Change-level risk · candidate Kendall τ-b = {tau:.2f}")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    positions = np.arange(len(changes))
    for ax, (key, title) in zip(list(axes.flat)[1:], METRICS.items()):
        for i, method in enumerate(METHODS):
            values = [r[key] for r in metrics if r["method"] == method]
            ax.scatter(positions + (i - 1.5) * .14, values, label=method, s=32)
        ax.set(xticks=positions, xticklabels=[row["label"] for row in changes],
               xlabel="Incoming CWEs per change", title=title)
        if key != "auroc":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes.flat:
        ax.grid(alpha=.2)
    axes[0, 1].legend(fontsize=8)
    fig.savefig(output / "incoming_comparison.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset-seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/rq3_incoming_comparison"))
    args = parser.parse_args()
    outputs = Path("outputs")
    candidates = [path for path in outputs.glob(f"incoming_*_subsetseed{args.subset_seed}_*")
                  if (path / "update/summary.json").is_file()]
    candidates.sort(key=lambda p: (int(p.name.split("_")[1]), int(p.name.rsplit("_", 1)[1])))
    if not candidates:
        parser.error("No completed incoming candidate updates found for this subset seed.")

    baseline = read_candidate(outputs / "update_seed42",
                              Path("data/processed/cve_25_22/manifest.json"))
    reference_manifest, reference_config, reference_cohort = baseline[:3]
    runs = [(p.name, read_candidate(p / "update", p / "data/manifest.json")) for p in candidates]
    runs.append(("full_update", baseline))
    changes, metrics = [], []
    for name, (manifest, config, cohort, mean_rcm, flips, rankings) in runs:
        if (cohort != reference_cohort or manifest["old_cwes"] != reference_manifest["old_cwes"]
                or config["seed"] != reference_config["seed"]
                or config["replay_fraction"] != reference_config["replay_fraction"]):
            raise ValueError(f"{name}: expected the same old test scores, update seed, and replay fraction.")
        count = len(manifest["incoming_cwes"])
        full = name == "full_update"
        label = f"{count} (full)" if full else str(count)
        if not full and sum(p.name.split("_")[1] == str(count) for p in candidates) > 1:
            label += f" #{name.rsplit('_', 1)[1]}"
        eligible = sum(truth == old for truth, old, _ in cohort.values())
        changes.append({"change": name, "label": label, "reference": full,
                        "incoming_count": count, "incoming_cwes": " ".join(manifest["incoming_cwes"]),
                        "eligible_tests": eligible, "negative_flips": flips,
                        "flip_rate": flips / eligible, "mean_rcm": mean_rcm})
        metrics.extend({"change": name, "method": method,
                        **{key: result.get(key) for key in
                           (*METRICS, "average_precision", "flips_found_at_5pct",
                            "tests_for_80pct_flip_recall")}}
                       for method, result in rankings.items())
        print(f"{label:>9}: {flips:>4} flips ({flips / eligible:.2%}), mean RCM {mean_rcm:.4f}")

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in [("changes.csv", changes), ("ranking_metrics.csv", metrics)]:
        with (output / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    correlations = {}
    for name, rows in [("candidates", changes[:-1]), ("including_full_update", changes)]:
        result = kendalltau([r["mean_rcm"] for r in rows], [r["flip_rate"] for r in rows])
        correlations[name] = {"changes": len(rows),
                              "tau_b": float(result.statistic) if np.isfinite(result.statistic) else None,
                              "p_value": float(result.pvalue) if np.isfinite(result.pvalue) else None}
    (output / "change_correlation.json").write_text(json.dumps(correlations, indent=2) + "\n",
                                                    encoding="utf-8")
    tau = correlations["candidates"]["tau_b"]
    plot(output, changes, metrics, tau if tau is not None else float("nan"))
    print(f"Saved comparison to {output}")


if __name__ == "__main__":
    main()
