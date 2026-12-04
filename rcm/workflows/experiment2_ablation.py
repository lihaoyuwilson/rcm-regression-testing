"""Experiment 2: RCM-vs-softmax class ablation and paired confidence intervals.

python -m rcm.workflows.experiment2_ablation
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rcm.analysis import evaluate_subset, paired_bootstrap, prepare_ablation

CONDITIONS = (
    ("all_classes", ()),
    ("exclude_CWE-770", ("CWE-770",)),
    ("exclude_CWE-787", ("CWE-787",)),
    ("exclude_both", ("CWE-770", "CWE-787")),
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--regressions", type=Path,
                   default=Path("outputs/update_seed42/old_test_regressions.csv"))
    p.add_argument("--manifest", type=Path,
                   default=Path("data/processed/cve_25_22/manifest.json"))
    p.add_argument("--output-dir", type=Path,
                   default=Path("outputs/experiment2_seed42"))
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--seed", type=int, default=3407)
    args = p.parse_args()
    with args.regressions.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Regression CSV contains no records")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if "CWE-770" not in manifest["label_to_id"] or "CWE-787" not in manifest["label_to_id"]:
        raise ValueError("This experiment requires CWE-770 and CWE-787 in the manifest")

    # Verify data labels before filtering, including all originally incorrect rows.
    for r in rows:
        truth = int(r["true_label"])
        old_ok = int(r["old_correct"])
        updated = int(r["updated_prediction"])
        flip = int(r["negative_flip"])
        if flip != int(old_ok == 1 and updated != truth):
            raise ValueError(f"Inconsistent negative flip label for {r['cve_id']}")
    if len({r["cve_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate CVE IDs in input")

    summaries = []
    detail = {}
    for name, excluded in CONDITIONS:
        labels, rcm, softmax = prepare_ablation(rows, manifest["label_to_id"], excluded)
        metric = evaluate_subset(labels, rcm, softmax)
        ci = paired_bootstrap(labels, rcm, softmax,
                              replicates=args.bootstrap, seed=args.seed)
        one = {
            "condition": name,
            "excluded_cwes": list(excluded),
            "eligible_tests": int(len(labels)),
            "negative_flips": int(labels.sum()),
            "flip_prevalence": float(labels.mean()),
        }
        for prefix, part in (("rcm", metric["rcm"]),
                             ("softmax", metric["softmax"]),
                             ("delta", metric["delta_rcm_minus_softmax"])):
            for key in ("auroc", "average_precision", "recall_at_5pct",
                        "recall_at_10pct", "budget_for_80pct_flip_recall"):
                one[f"{prefix}_{key}"] = part[key]
        for key, interval in ci["intervals"].items():
            one[f"delta_{key}_ci_lower"] = interval["ci_lower"]
            one[f"delta_{key}_ci_upper"] = interval["ci_upper"]
        summaries.append(one)
        detail[name] = {"population": {
            "excluded_cwes": list(excluded), "eligible_tests": int(len(labels)),
            "negative_flips": int(labels.sum())},
            "metrics": metric, "paired_bootstrap": ci}
        delta5 = metric["delta_rcm_minus_softmax"]["recall_at_5pct"]
        delta10 = metric["delta_rcm_minus_softmax"]["recall_at_10pct"]
        print(f"{name:19} N={len(labels):5d} flips={int(labels.sum()):3d} "
              f"Δ Recall@5%={delta5:+.4f} Δ Recall@10%={delta10:+.4f} "
              f"Δ AP={metric['delta_rcm_minus_softmax']['average_precision']:+.4f}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "ablation_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    report = {
        "experiment": "evaluation-only CWE exclusions",
        "input_regressions": str(args.regressions),
        "bootstrap": {
            "replicates": args.bootstrap, "seed": args.seed,
            "resample_unit": "eligible CVE test row, paired between methods",
            "interval": "2.5th and 97.5th percentiles of resampled metric differences",
        },
        "conditions": detail,
        "interpretation_limits": [
            "Exclusions change the test population and prevalence, not the training or update.",
            "Rankings are recomputed only among remaining eligible examples; no RCM scores are recomputed.",
            "These are exploratory post-hoc ablations, not an unbiased validation of a chosen class subset.",
            "CIs quantify test-row uncertainty for this specific update; they do not show generalization across model seeds or updates.",
            "CVE descriptions may be correlated or near-duplicate, so naive row bootstrap may understate uncertainty.",
            "For Budget@80%, negative delta favors RCM; for AUROC/AP/Recall, positive delta favors RCM.",
        ],
    }
    (args.output_dir / "ablation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output_dir / 'ablation_comparison.csv'}")
    print(f"Saved {args.output_dir / 'ablation_report.json'}")


if __name__ == "__main__":
    main()
