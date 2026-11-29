"""Reproduce the saved single-update RQ1 APFD and RQ2 diagnostic analysis.

Uses exported CSVs and a pinned local CWE XML catalog; no training or network.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def evaluate_ranking(ranked):
    flips = ranked["negative_flip"].to_numpy()
    n, m = len(flips), int(flips.sum())
    if not n or not m:
        raise ValueError("Ranking requires nonempty eligible cases and negative flips")
    positions = np.flatnonzero(flips == 1) + 1
    result = {"APFD": 1 - positions.sum() / (n * m) + 1 / (2 * n)}
    for budget in [1, 5, 10, 20]:
        k = int(np.ceil(n * budget / 100))
        result[f"Recall@{budget}%"] = flips[:k].sum() / m
    target = int(np.ceil(0.8 * m))
    result["Tests_for_80%"] = int(positions[target - 1])
    result["Budget_for_80%"] = positions[target - 1] / n
    return result


def validate_inputs(reg, pre, train, test, manifest):
    """Check the exported predictions against the held-out labels and pre-update CSV."""
    old = {manifest["label_to_id"][c] for c in manifest["old_cwes"]}
    new = {manifest["label_to_id"][c] for c in manifest["incoming_cwes"]}
    assert old.isdisjoint(new)
    assert reg.cve_id.is_unique and pre.cve_id.is_unique
    assert not reg.isna().any().any() and not pre.isna().any().any()
    assert set(reg.true_label) <= old and set(reg.old_prediction) <= old
    assert set(reg.predicted_culprit) <= new
    assert set(reg.updated_prediction) <= old | new
    assert set(reg.old_correct) <= {0, 1} and set(reg.negative_flip) <= {0, 1}
    assert np.array_equal(reg.old_correct, (reg.true_label == reg.old_prediction).astype(int))
    assert np.array_equal(reg.negative_flip, ((reg.old_correct == 1) & (reg.updated_prediction != reg.true_label)).astype(int))
    assert np.allclose(reg.rcm, reg.incoming_similarity - reg.own_similarity, atol=1e-6, rtol=0)
    assert np.isfinite(reg.select_dtypes(include="number")).all().all()
    assert reg.softmax_margin_risk.between(0, 1).all()
    pd.testing.assert_frame_equal(reg[pre.columns].sort_values("cve_id").reset_index(drop=True), pre.sort_values("cve_id").reset_index(drop=True), check_exact=False, rtol=1e-12, atol=1e-12)
    assert train.cve_id.is_unique and test.cve_id.is_unique
    assert set(train.cve_id).isdisjoint(test.cve_id)
    expected = test.loc[test.label.isin(old), ["cve_id", "label"]].set_index("cve_id").sort_index()
    actual = reg.set_index("cve_id")[["true_label"]].rename(columns={"true_label": "label"}).sort_index()
    pd.testing.assert_frame_equal(expected, actual)
    assert set(train.label) == old | new
    assert set(train.cwe_id) == set(manifest["label_to_id"])
    assert (train.cwe_id.map(manifest["label_to_id"]) == train.label).all()
    print("Input checks passed: pre-update scores, labels, negative flips and train/test CVE IDs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regressions", type=Path, required=True)
    parser.add_argument("--preupdate", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cwe-xml", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    OUT = args.output_dir
    OUT.mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(args.regressions)
    pre = pd.read_csv(args.preupdate)
    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")
    validate_inputs(reg, pre, train, test, manifest)
    eligible = reg[reg["old_correct"] == 1].copy()
    if not eligible.negative_flip.sum():
        raise ValueError("No negative flips among eligible tests")
    xml_data = args.cwe_xml.read_bytes()
    root = ET.fromstring(xml_data)
    label_to_cwe = {v: k for k, v in manifest["label_to_id"].items()}
    flips = eligible[eligible["negative_flip"] == 1].copy()
    incoming_ids = {manifest["label_to_id"][c] for c in manifest["incoming_cwes"]}
    incoming_flips = flips[flips.updated_prediction.isin(incoming_ids)].copy()
    historical_flips = flips[~flips.updated_prediction.isin(incoming_ids)].copy()
    if incoming_flips.empty or historical_flips.empty:
        raise ValueError("This analysis requires both incoming and historical flips")
    print(f"Eligible: {len(eligible)}, flips: {len(flips)}, incoming: {len(incoming_flips)}, historical: {len(historical_flips)}")

    # APFD and fixed-budget recall
    strategies = {
        "RCM": "rcm",
        "Softmax": "softmax_margin_risk",
        "A-only": "incoming_similarity"
    }

    results = []

    for name, column in strategies.items():
        ranked = eligible.sort_values(
            [column, "cve_id"],
            ascending=[False, True]
        )

        results.append({
            "Strategy": name,
            **evaluate_ranking(ranked)
        })

    random_results = []

    for seed in range(1000):
        ranked = eligible.sample(frac=1, random_state=seed)
        random_results.append(evaluate_ranking(ranked))

    random_df = pd.DataFrame(random_results)

    results.append({
        "Strategy": "Random",
        **random_df.mean().to_dict()
    })

    apfd_results = pd.DataFrame(results)

    apfd_results.to_csv(
        OUT / "rq1_apfd_results.csv", index=False
    )

    random_df.to_csv(
        OUT / "rq1_random_trials.csv", index=False
    )

    print(apfd_results.round(4).to_string(index=False))
    print("\nRandom APFD standard deviation:",
          random_df["APFD"].std())
    print("\nResults saved to:", OUT)

    # APFD plot

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        apfd_results["Strategy"],
        apfd_results["APFD"] * 100,
        color=["#2563eb", "#f59e0b", "#16a34a", "#94a3b8"]
    )

    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set_ylim(0, 110)
    ax.set_ylabel("APFD (%)")
    ax.set_title("Regression Test Prioritization — APFD")
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig(OUT / "rq1_apfd_comparison.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    # CWE View 1000 direct relations

    ns = {"cwe": root.tag.split("}")[0].strip("{")}

    parents = defaultdict(set)
    weakness_names = {}

    for weakness in root.findall(".//cwe:Weakness", ns):
        source = "CWE-" + weakness.attrib["ID"]
        weakness_names[source] = weakness.attrib["Name"]

        for rel in weakness.findall(
            "cwe:Related_Weaknesses/cwe:Related_Weakness", ns
        ):
            if rel.get("View_ID") != "1000":
                continue

            target = "CWE-" + rel.attrib["CWE_ID"]
            nature = rel.attrib["Nature"]

            if nature == "ChildOf":
                parents[source].add(target)

            elif nature == "ParentOf":
                parents[target].add(source)


    def relationship(original, destination):
        if original not in weakness_names or destination not in weakness_names:
            return "Unknown"

        if original == destination:
            return "Same"

        if destination in parents[original]:
            return "Parent"

        if original in parents[destination]:
            return "Child"

        if parents[original] & parents[destination]:
            return "Sibling"

        return "No direct relationship"


    assert len(weakness_names) > 0
    assert sum(map(len, parents.values())) > 0

    print("Weaknesses loaded:", len(weakness_names))
    print("Hierarchy edges:", sum(map(len, parents.values())))

    missing = set(label_to_cwe.values()) - set(weakness_names)
    print("Missing experiment CWEs:", missing)
    assert not missing, "Some experiment classes are missing from the catalog."

    # Actual and predicted taxonomy relations
    related_types = {"Parent", "Child", "Sibling"}

    taxonomy = flips.copy()

    for col in ["true_label", "predicted_culprit", "updated_prediction"]:
        taxonomy[col + "_cwe"] = taxonomy[col].map(label_to_cwe)

    taxonomy["actual_relationship"] = [
        relationship(a, b)
        for a, b in zip(
            taxonomy["true_label_cwe"],
            taxonomy["updated_prediction_cwe"]
        )
    ]

    taxonomy["predicted_relationship"] = [
        relationship(a, b)
        for a, b in zip(
            taxonomy["true_label_cwe"],
            taxonomy["predicted_culprit_cwe"]
        )
    ]

    taxonomy["destination_type"] = np.where(
        taxonomy["updated_prediction"].isin(incoming_ids),
        "Incoming", "Historical"
    )

    tax_incoming = taxonomy[
        taxonomy["destination_type"] == "Incoming"
    ].copy()

    print("ACTUAL DESTINATION RELATIONSHIPS")
    print(pd.crosstab(
        taxonomy["actual_relationship"],
        taxonomy["destination_type"]
    ))

    print("\nPREDICTED CULPRIT RELATIONSHIPS")
    print(tax_incoming["predicted_relationship"].value_counts())

    print("\nActual related rate (incoming flips):")
    print(tax_incoming["actual_relationship"].isin(related_types).mean())

    print("\nPredicted related rate (incoming flips):")
    print(tax_incoming["predicted_relationship"].isin(related_types).mean())

    taxonomy.to_csv(OUT / "rq2_taxonomy_pairs.csv", index=False)

    # Uniform and training-frequency baselines
    candidates = sorted(incoming_ids)

    counts = (
        train[train["label"].isin(candidates)]["label"]
        .value_counts()
        .reindex(candidates, fill_value=0)
        .to_numpy(dtype=float)
    )

    uniform_weights = np.ones(len(candidates)) / len(candidates)
    frequency_weights = counts / counts.sum()

    uniform_related = []
    frequency_related = []
    frequency_top1 = []

    for _, row in tax_incoming.iterrows():

        original = row["true_label_cwe"]

        related = np.array([
            relationship(original, label_to_cwe[c])
            in related_types
            for c in candidates
        ], dtype=float)

        uniform_related.append(related @ uniform_weights)
        frequency_related.append(related @ frequency_weights)

        actual = int(row["updated_prediction"])
        frequency_top1.append(
            frequency_weights[candidates.index(actual)]
        )

    observed_actual = (
        tax_incoming["actual_relationship"]
        .isin(related_types).mean()
    )

    observed_predicted = (
        tax_incoming["predicted_relationship"]
        .isin(related_types).mean()
    )

    observed_top1 = (
        tax_incoming["predicted_culprit"] ==
        tax_incoming["updated_prediction"]
    ).mean()

    chance_results = pd.DataFrame([
        {
            "Metric": "Actual destination taxonomy agreement",
            "Observed": observed_actual,
            "Uniform chance": np.mean(uniform_related),
            "Frequency-weighted chance": np.mean(frequency_related)
        },
        {
            "Metric": "Predicted culprit taxonomy agreement",
            "Observed": observed_predicted,
            "Uniform chance": np.mean(uniform_related),
            "Frequency-weighted chance": np.mean(frequency_related)
        },
        {
            "Metric": "Culprit Top-1 accuracy",
            "Observed": observed_top1,
            "Uniform chance": 1 / len(candidates),
            "Frequency-weighted chance": np.mean(frequency_top1)
        }
    ])

    chance_results.to_csv(
        OUT / "rq2_chance_comparison.csv", index=False
    )

    print(chance_results.round(4).to_string(index=False))

    # Chance comparison plot

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(chance_results))
    width = 0.25

    columns = [
        "Observed",
        "Uniform chance",
        "Frequency-weighted chance"
    ]

    colors = ["#2563eb", "#94a3b8", "#d97706"]

    for i, (column, color) in enumerate(zip(columns, colors)):
        bars = ax.bar(
            x + (i - 1) * width,
            chance_results[column] * 100,
            width,
            label=column,
            color=color
        )
        ax.bar_label(bars, fmt="%.1f%%", padding=3)

    ax.set_xticks(x)
    ax.set_xticklabels([
        "Actual destination\nrelationship",
        "Predicted culprit\nrelationship",
        "Culprit Top-1\naccuracy"
    ])

    ax.set_ylabel("Percentage (%)")
    ax.set_title("RQ2: Diagnostic and Taxonomy Agreement vs. Chance")
    ax.set_ylim(0, 60)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig(
        OUT / "rq2_chance_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    # Per-class modal culprit voting
    def tied_modes(series):
        counts = series.value_counts()
        if counts.empty:
            return []
        return sorted(counts[counts == counts.max()].index.tolist())

    rows = []

    for old_id, group in eligible.groupby("true_label"):

        predicted = tied_modes(group["predicted_culprit"])

        actual_group = incoming_flips[
            incoming_flips["true_label"] == old_id
        ]

        if actual_group.empty:
            continue

        actual = tied_modes(actual_group["updated_prediction"])

        rows.append({
            "Old_CWE": label_to_cwe[old_id],
            "Eligible_samples": len(group),
            "Incoming_flips": len(actual_group),
            "Predicted_dominant": ", ".join(
                label_to_cwe[c] for c in predicted
            ),
            "Actual_dominant": ", ".join(
                label_to_cwe[c] for c in actual
            ),
            "Match": bool(set(predicted) & set(actual)),
            "Prediction_tie": len(predicted) > 1,
            "Actual_tie": len(actual) > 1
        })

    dominant = pd.DataFrame(rows)

    dominant.to_csv(
        OUT / "rq2_dominant_destinations.csv",
        index=False
    )

    print(dominant.to_string(index=False))

    print("\nClasses evaluated:", len(dominant))
    print("Matching classes:", dominant["Match"].sum())
    print("Class-level agreement:", dominant["Match"].mean())

    stable = dominant[dominant["Incoming_flips"] >= 10]

    print("\nClasses with at least 10 incoming flips:", len(stable))
    print("Agreement for these classes:", stable["Match"].mean())

    # Marginal-frequency permutation nulls
    rng = np.random.default_rng(42)
    N_PERM = 10000

    originals = tax_incoming["true_label"].to_numpy()
    actuals = tax_incoming["updated_prediction"].to_numpy()
    predictions = tax_incoming["predicted_culprit"].to_numpy()

    num_classes = len(label_to_cwe)

    related_matrix = np.zeros(
        (num_classes, num_classes), dtype=bool
    )

    for a in label_to_cwe:
        for b in label_to_cwe:
            related_matrix[a, b] = (
                relationship(
                    label_to_cwe[a],
                    label_to_cwe[b]
                ) in related_types
            )

    observed = np.array([
        related_matrix[originals, actuals].mean(),
        related_matrix[originals, predictions].mean(),
        (actuals == predictions).mean()
    ])

    null_results = np.zeros((N_PERM, 3))

    for i in range(N_PERM):

        shuffled_actuals = rng.permutation(actuals)
        shuffled_predictions = rng.permutation(predictions)

        null_results[i] = [
            related_matrix[
                originals, shuffled_actuals
            ].mean(),

            related_matrix[
                originals, shuffled_predictions
            ].mean(),

            (actuals == shuffled_predictions).mean()
        ]

    names = [
        "Actual destination taxonomy agreement",
        "Predicted culprit taxonomy agreement",
        "Culprit Top-1 accuracy"
    ]

    permutation_results = pd.DataFrame({
        "Metric": names,
        "Observed": observed,
        "Permutation_mean": null_results.mean(axis=0),
        "Null_2.5_percentile": np.quantile(
            null_results, 0.025, axis=0
        ),
        "Null_97.5_percentile": np.quantile(
            null_results, 0.975, axis=0
        ),
        "P_value": (
            1 + (null_results >= observed).sum(axis=0)
        ) / (N_PERM + 1)
    })

    permutation_results["Enrichment"] = (
        permutation_results["Observed"] /
        permutation_results["Permutation_mean"]
    )

    permutation_results.to_csv(
        OUT / "rq2_permutation_results.csv",
        index=False
    )

    pd.DataFrame(
        null_results, columns=names
    ).to_csv(
        OUT / "rq2_permutation_trials.csv",
        index=False
    )

    print(permutation_results.round(5).to_string(index=False))

    # Diagnostic triage and rank comparison

    threshold = eligible["rcm"].quantile(0.90)

    triage = taxonomy.copy()

    triage["High_RCM"] = triage["rcm"] >= threshold

    triage["Category"] = np.select(
        [
            triage["destination_type"] == "Historical",
            triage["High_RCM"]
        ],
        [
            "Historical-class flip",
            "High-RCM incoming flip"
        ],
        default="Lower-RCM incoming flip"
    )

    triage["Actual_related"] = (
        triage["actual_relationship"].isin(related_types)
    )

    triage["Predicted_related"] = (
        triage["predicted_relationship"].isin(related_types)
    )

    triage["Culprit_correct"] = (
        triage["predicted_culprit"] ==
        triage["updated_prediction"]
    )

    triage_summary = triage.groupby("Category").agg(
        Count=("cve_id", "count"),
        Mean_RCM=("rcm", "mean"),
        Median_RCM=("rcm", "median"),
        Actual_taxonomy_rate=("Actual_related", "mean"),
        Predicted_taxonomy_rate=("Predicted_related", "mean"),
        Culprit_accuracy=("Culprit_correct", "mean")
    ).reset_index()

    triage_summary["Share"] = (
        triage_summary["Count"] / len(triage)
    )

    triage_summary.loc[
        triage_summary["Category"] == "Historical-class flip",
        "Culprit_accuracy"
    ] = np.nan

    u, p = mannwhitneyu(
        incoming_flips["rcm"],
        historical_flips["rcm"],
        alternative="two-sided"
    )

    effect_size = (
        2 * u / (len(incoming_flips) * len(historical_flips)) - 1
    )

    print("High-RCM threshold:", threshold)

    print("\nTRIAGE RESULTS")
    print(triage_summary.round(4).to_string(index=False))

    print("\nIncoming vs historical RCM comparison")
    print("Mann-Whitney U:", u)
    print("P-value:", p)
    print("Rank-biserial effect size:", effect_size)

    triage.to_csv(
        OUT / "rq2_triage_cases.csv",
        index=False
    )

    triage_summary.to_csv(
        OUT / "rq2_triage_summary.csv",
        index=False
    )

    pd.DataFrame([{
        "high_rcm_threshold": threshold,
        "quantile": 0.90,
        "mann_whitney_u": u,
        "p_value": p,
        "rank_biserial_effect_size": effect_size
    }]).to_csv(
        OUT / "rq2_triage_statistics.csv",
        index=False
    )

    metadata = {
        "eligible_samples": len(eligible), "negative_flips": int(len(flips)),
        "old_test_samples": len(reg), "incoming_flips": len(incoming_flips),
        "historical_flips": len(historical_flips),
        "old_classes": len(manifest["old_cwes"]), "incoming_classes": len(incoming_ids),
        "cwe_version": root.attrib["Version"], "cwe_date": root.attrib["Date"],
        "cwe_sha256": hashlib.sha256(xml_data).hexdigest(), "taxonomy_view": 1000,
        "apfd_random_trials": 1000, "permutation_trials": N_PERM,
        "permutation_seed": 42, "high_rcm_quantile": 0.90,
        "high_rcm_threshold": float(threshold),
        "limitations": ["Single observed update; no causal or cross-update inference",
                        "Taxonomy agreement is structural, not manual semantic validation",
                        "Dominant destination uses pre-update votes, not centroid-to-centroid similarity",
                        "High-risk threshold is exploratory; permutation assumes exchangeability",
                        "One negative flip is one APFD detection target"]
    }
    (OUT / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
