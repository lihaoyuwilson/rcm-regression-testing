"""RQ2: can the frozen V0 tell where a flipped test will go, and why?

On the seed-42 base run: CWE-taxonomy relation of each flip's original and
destination class (MITRE CWE View 1000), predicted-culprit accuracy, class-level
dominant destinations, permutation and frequency nulls, a high-RCM triage, and
class-level chance baselines for dominant-destination voting, and the
summary of the two-reviewer manual check of 30 sampled flips.

Analysis by Md Ariful Hossain, run here on the shared pipeline outputs. Ranking
metrics (APFD, recall at budget) are computed for every method in RQ1.
"""
from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from .config import run_for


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


def taxonomy_analysis(reg, pre, train, test, manifest, xml_data, OUT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    validate_inputs(reg, pre, train, test, manifest)
    eligible = reg[reg["old_correct"] == 1].copy()
    if not eligible.negative_flip.sum():
        raise ValueError("No negative flips among eligible tests")
    root = ET.fromstring(xml_data)
    label_to_cwe = {v: k for k, v in manifest["label_to_id"].items()}
    flips = eligible[eligible["negative_flip"] == 1].copy()
    incoming_ids = {manifest["label_to_id"][c] for c in manifest["incoming_cwes"]}
    incoming_flips = flips[flips.updated_prediction.isin(incoming_ids)].copy()
    historical_flips = flips[~flips.updated_prediction.isin(incoming_ids)].copy()
    if incoming_flips.empty or historical_flips.empty:
        raise ValueError("This analysis requires both incoming and historical flips")
    print(f"Eligible: {len(eligible)}, flips: {len(flips)}, incoming: {len(incoming_flips)}, historical: {len(historical_flips)}")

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
        "permutation_trials": N_PERM,
        "permutation_seed": 42, "high_rcm_quantile": 0.90,
        "high_rcm_threshold": float(threshold),
        "limitations": ["Single observed update; no causal or cross-update inference",
                        "Taxonomy agreement is structural, not manual semantic validation",
                        "Dominant destination uses pre-update votes, not centroid-to-centroid similarity",
                        "High-risk threshold is exploratory; permutation assumes exchangeability",
                        "Ranking metrics (APFD, recall) are reported with RQ1"]
    }
    (OUT / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    return dominant


def _modes(values):
    counts = values.value_counts()
    return tuple(sorted(counts[counts == counts.max()].index))


def class_chance(reg, train, manifest, dominant_reference, output, seed=3407, trials=10000):
    """Class-level chance for pre-update culprit voting, with tie-aware scoring."""
    names = {v: k for k, v in manifest["label_to_id"].items()}
    candidates = list(manifest["incoming_cwes"])
    eligible = reg[reg.old_correct == 1].copy()
    flips = eligible[(eligible.negative_flip == 1) & eligible.updated_prediction.map(names).isin(candidates)]
    if not (reg.cve_id.is_unique and len(eligible) and len(flips)):
        raise ValueError("Class chance needs unique CVE IDs, eligible tests and incoming flips")
    rows = []
    for old_id, g in eligible.groupby("true_label"):
        f = flips[flips.true_label == old_id]
        if f.empty:
            continue
        p = tuple(names[i] for i in _modes(g.predicted_culprit))
        a = tuple(names[i] for i in _modes(f.updated_prediction))
        if len(p) != 1:
            raise ValueError("Single-label guessing baselines require unique predicted modes")
        rows.append(dict(Old_CWE=names[old_id], Eligible_samples=len(g), Incoming_flips=len(f),
                         Predicted_dominant=p[0], Actual_dominant=", ".join(a), Match=bool(set(p) & set(a)),
                         Prediction_tie=False, Actual_tie=len(a) > 1))
    d = pd.DataFrame(rows)
    pd.testing.assert_frame_equal(d, dominant_reference, check_dtype=False)
    counts = train[train.cwe_id.isin(candidates)].cwe_id.value_counts().reindex(candidates, fill_value=0)
    weights = counts / counts.sum()
    rng = np.random.default_rng(seed)
    summary, per_class, null_rows = [], [], []
    for group, g in [("All old CWEs with incoming flips", d), ("Old CWEs with >=10 incoming flips", d[d.Incoming_flips >= 10])]:
        g = g.reset_index(drop=True)
        n = len(g)
        if n == 0:
            continue
        actual = [set(a.split(", ")) for a in g.Actual_dominant]
        pred = g.Predicted_dominant.to_numpy()
        matrix = np.array([[p in a for p in pred] for a in actual], dtype=bool)
        observed = int(np.diag(matrix).sum())
        expected_uniform = np.array([len(a) / len(candidates) for a in actual])
        expected_weighted = np.array([weights.loc[sorted(a)].sum() for a in actual])
        expected_perm = matrix.mean(axis=1)
        null = np.array([matrix[np.arange(n), rng.permutation(n)].sum() for _ in range(trials)])
        summary.append(dict(
            Group=group, Classes=n, Observed_matches=observed, Observed_rate=observed / n,
            Uniform_expected_rate=expected_uniform.mean(), Uniform_expected_matches=expected_uniform.sum(),
            Training_frequency_expected_rate=expected_weighted.mean(),
            Training_frequency_expected_matches=expected_weighted.sum(),
            Permutation_expected_rate=expected_perm.mean(), Permutation_expected_matches=expected_perm.sum(),
            Permutation_simulated_rate=null.mean() / n, Permutation_null_2_5=np.quantile(null / n, .025),
            Permutation_null_97_5=np.quantile(null / n, .975),
            Permutation_exceedances=int((null >= observed).sum()),
            Permutation_p=(1 + (null >= observed).sum()) / (trials + 1), Permutation_trials=trials, Seed=seed,
            Observed_to_permutation_ratio=(observed / n) / expected_perm.mean(),
            Unique_actual_mode_classes=int((~g.Actual_tie).sum()),
            Unique_actual_mode_matches=int((g.Match & ~g.Actual_tie).sum())))
        for j, row in g.iterrows():
            per_class.append({**row.to_dict(), "Group": group, "Uniform_match_probability": expected_uniform[j],
                              "Training_frequency_match_probability": expected_weighted[j],
                              "Permutation_match_probability": expected_perm[j]})
        null_rows.extend(dict(Group=group, Trial=i + 1, Matches=int(v), Rate=v / n) for i, v in enumerate(null))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(output / "rq2_class_chance_summary.csv", index=False)
    pd.DataFrame(per_class).to_csv(output / "rq2_class_chance_details.csv", index=False)
    pd.DataFrame(null_rows).to_csv(output / "rq2_class_chance_permutations.csv", index=False)
    print(pd.DataFrame(summary).round(6).to_string(index=False))
    return pd.DataFrame(summary)


# Manual diagnostic review (Md Ariful Hossain): ratings live in results/ariful_seed42/followup/.
REVIEW = Path("results/ariful_seed42/followup/rq2_review_results.csv")


def kappa(a,b):
    """Cohen's kappa over Y/N/U ratings."""
    a,b=np.asarray(a),np.asarray(b)
    p=(a==b).mean()
    e=sum((a==r).mean()*(b==r).mean() for r in ('Y','N','U'))
    return (p-e)/(1-e) if e<1 else None

def review_summary(d):
    """Two reviewers' ratings of 30 sampled flips: support counts, agreement, Cohen's kappa."""
    assert len(d)==30 and d.Review_ID.is_unique and d.Category.value_counts().eq(10).all()
    rows=[]
    for name,g in list(d.groupby('Category',sort=True))+[('Overall',d)]:
        row={'Category':name,'Sample_n':len(g)}
        for i in (1,2):
            a,b=g[f'R{i}_Rating_A'],g[f'R{i}_Rating_B']
            assert a.isin(['Y','N','U']).all() and b.isin(['Y','N','U']).all()
            p=pd.Series(np.where(g.Original_side=='A',b,a),index=g.index)
            assert p.eq(g[f'R{i}_Predicted_support']).all()
            for label,code in [('Supported','Y'),('Not_supported','N'),('Unclear','U')]:
                row[f'R{i}_{label}']=int(p.eq(code).sum())
            row[f'R{i}_Both_supported']=int((a.eq('Y')&b.eq('Y')).sum())
        a,b=g.R1_Predicted_support,g.R2_Predicted_support
        eq=a.eq(b)
        row.update(Both_reviewers_support=int((eq&a.eq('Y')).sum()),Both_reviewers_not_support=int((eq&a.eq('N')).sum()),Both_reviewers_unclear=int((eq&a.eq('U')).sum()),Disagreements=int((~eq).sum()),Agreement_rate=float(eq.mean()),Cohens_kappa_predicted=kappa(a,b),Cohens_kappa_all_candidate_ratings=kappa(pd.concat([g.R1_Rating_A,g.R1_Rating_B]),pd.concat([g.R2_Rating_A,g.R2_Rating_B])))
        rows.append(row)
    return pd.DataFrame(rows)


def write_readme(out):
    """RQ2 summary in Markdown, built from the CSVs this stage wrote."""
    out = Path(out)
    meta = json.loads((out / "analysis_metadata.json").read_text())
    chance = pd.read_csv(out / "rq2_chance_comparison.csv").set_index("Metric")
    perm = pd.read_csv(out / "rq2_permutation_results.csv").set_index("Metric")
    pct = lambda v: "n/a" if pd.isna(v) else f"{100 * v:.1f}%"
    lines = ["# RQ2: where do flips go, and can V0 tell?", "",
             f"Base run: {meta['eligible_samples']:,} old-class tests V0 got right, "
             f"{meta['negative_flips']} negative flips: {meta['incoming_flips']} into incoming classes, "
             f"{meta['historical_flips']} into other old classes. CWE {meta['cwe_version']} ({meta['cwe_date']}), "
             f"View {meta['taxonomy_view']}; {meta['permutation_trials']:,} permutations.", "",
             f"## Flips into incoming classes ({meta['incoming_flips']})", "",
             "| Measure | Observed | Uniform | Frequency-weighted | Permutation mean (95% null) | Enrichment | p |",
             "|---|---|---|---|---|---|---|"]
    labels = {"Actual destination taxonomy agreement": "Destination related to the true CWE",
              "Predicted culprit taxonomy agreement": "Predicted culprit related to the true CWE",
              "Culprit Top-1 accuracy": "Predicted culprit = actual destination"}
    for metric, label in labels.items():
        c, r = chance.loc[metric], perm.loc[metric]
        lines.append(f"| {label} | **{pct(r['Observed'])}** | {pct(c['Uniform chance'])} | "
                     f"{pct(c['Frequency-weighted chance'])} | {pct(r['Permutation_mean'])} "
                     f"({pct(r['Null_2.5_percentile'])}-{pct(r['Null_97.5_percentile'])}) | "
                     f"{r['Enrichment']:.2f}x | {r['P_value']:.4f} |")
    lines += ["", "Related = direct parent, child or sibling in the taxonomy. The predicted culprit is the incoming "
              "class whose centroid is closest to the test in V0's embedding space.", ""]
    path = out / "rq2_class_chance_summary.csv"
    if path.is_file():
        lines += ["## Dominant destination per old class", "",
                  "| Classes | Matches | Uniform | Frequency-weighted | Permutation | Ratio to permutation | p |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in pd.read_csv(path).iterrows():
            lines.append(f"| {r['Group']} | **{int(r['Observed_matches'])}/{int(r['Classes'])} "
                         f"({pct(r['Observed_rate'])})** | {pct(r['Uniform_expected_rate'])} | "
                         f"{pct(r['Training_frequency_expected_rate'])} | {pct(r['Permutation_expected_rate'])} | "
                         f"{r['Observed_to_permutation_ratio']:.2f}x | {r['Permutation_p']:.4f} |")
        lines += ["", "Match: V0's most common predicted culprit for the class is among the most common actual "
                  "incoming destinations of its flips.", ""]
    triage = pd.read_csv(out / "rq2_triage_summary.csv")
    stats = pd.read_csv(out / "rq2_triage_statistics.csv").iloc[0]
    lines += [f"## High-RCM triage (top {100 * (1 - stats['quantile']):.0f}% RCM, threshold {stats['high_rcm_threshold']:.3f})", "",
              "| Category | Flips | Share | Mean RCM | Destination related | Culprit related | Culprit correct |",
              "|---|---|---|---|---|---|---|"]
    order = ["High-RCM incoming flip", "Lower-RCM incoming flip", "Historical-class flip"]
    for _, r in triage.set_index("Category").reindex(order).dropna(how="all").reset_index().iterrows():
        lines.append(f"| {r['Category']} | {int(r['Count'])} | {pct(r['Share'])} | {r['Mean_RCM']:.3f} | "
                     f"{pct(r['Actual_taxonomy_rate'])} | {pct(r['Predicted_taxonomy_rate'])} | {pct(r['Culprit_accuracy'])} |")
    lines += ["", f"Flips into incoming classes have higher RCM than old-to-old flips: Mann-Whitney U = "
              f"{stats['mann_whitney_u']:,.0f}, p = {stats['p_value']:.2g}, rank-biserial = "
              f"{stats['rank_biserial_effect_size']:.2f}.", ""]
    path = out / "review_summary.csv"
    if path.is_file():
        review = pd.read_csv(path).set_index("Category")
        overall = review.loc["Overall"]
        lines += ["## Manual review (Ariful's original export, 30 sampled flips, two reviewers)", "",
                  "| Category | Cases | Both reviewers say the culprit clue is supported | Agreement | Cohen's kappa |",
                  "|---|---|---|---|---|"]
        for cat, r in review.iterrows():
            kappa_value = "n/a" if pd.isna(r["Cohens_kappa_predicted"]) else f"{r['Cohens_kappa_predicted']:.2f}"
            lines.append(f"| {cat} | {int(r['Sample_n'])} | {int(r['Both_reviewers_support'])} | "
                         f"{pct(r['Agreement_rate'])} | {kappa_value} |")
        lines += ["", f"Exploratory, text-only evidence: both reviewers supported the clue in "
                  f"{int(overall['Both_reviewers_support'])} of {int(overall['Sample_n'])} cases.", ""]
    lines += ["## Limitations", ""] + [f"- {item}" for item in meta["limitations"]] + [""]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def run(cfg, results=None):
    base = cfg["base"]
    base_run = run_for(cfg, base["seed"], base["incoming"], base["replay_fraction"], base["strategy"])
    cwe_xml = Path(cfg["data"]["cwe_xml"])
    if not cwe_xml.is_file():
        raise SystemExit(f"RQ2 needs the MITRE CWE catalog XML at {cwe_xml} (see docs/reproduce.md).")
    data_dir = Path(cfg["data"]["prepared_dir"])
    out = Path(cfg["results"]) / "rq2"
    reg = pd.read_csv(base_run.directory / "old_test_regressions.csv")
    pre = pd.read_csv(base_run.preupdate_dir / "preupdate_scores.csv")
    manifest = json.loads((data_dir / "manifest.json").read_text())
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    dominant = taxonomy_analysis(reg, pre, train, test, manifest, cwe_xml.read_bytes(), out)
    class_chance(reg, train, manifest, dominant, out)
    if REVIEW.is_file():
        review_summary(pd.read_csv(REVIEW)).to_csv(out / "review_summary.csv", index=False)
    write_readme(out)
