"""Compare updates with 3-22 incoming classes (seed 42 by default).

Each size uses one random subset of the incoming CWEs (subset seed 42), the
same for every update seed. RCM is re-scored per subset, because its incoming
term only sees the classes that actually arrive. The 22-class point is the
base cell (`outputs/update_seed<s>`).
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import kendalltau

from rcm.workflows.rq3_compare import evaluate_run, summarise
from rcm.workflows.rq3_runs import SUBSET_SEED, SWEEP_SEEDS, incoming_update_dir, update_dir


def tau(xs, ys):
    if len(xs) < 3:
        return {"n": len(xs), "tau_b": None, "p_value": None}
    result = kendalltau(xs, ys)
    finite = np.isfinite(result.statistic)
    return {"n": len(xs), "tau_b": float(result.statistic) if finite else None,
            "p_value": float(result.pvalue) if finite else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset-seed", type=int, default=SUBSET_SEED)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SWEEP_SEEDS))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/rq3_incoming_comparison"))
    args = parser.parse_args()
    outputs = Path("outputs")
    candidates = sorted(outputs.glob(f"incoming_*_subsetseed{args.subset_seed}_*"),
                        key=lambda p: (int(p.name.split("_")[1]), int(p.name.rsplit("_", 1)[1])))
    sizes = [int(p.name.split("_")[1]) for p in candidates]
    levels, runs, info = [], {}, []
    for candidate, size in zip(candidates, sizes):
        label = str(size) if sizes.count(size) == 1 else f"{size} #{candidate.name.rsplit('_', 1)[1]}"
        manifest_path = candidate / "data/manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        levels.append(label)
        info.append({"level": label, "candidate": candidate.name,
                     "incoming_cwes": " ".join(manifest["incoming_cwes"])})
        for seed in args.seeds:
            run = incoming_update_dir(candidate, seed)
            if (run / "summary.json").is_file():
                runs[(label, seed)] = evaluate_run(run)
            else:
                print(f"Missing: {run}")
    levels.append("22 (all)")
    for seed in args.seeds:
        if (update_dir(seed) / "summary.json").is_file():
            runs[("22 (all)", seed)] = evaluate_run(update_dir(seed))
        else:
            print(f"Missing: {update_dir(seed)}")
    if not runs:
        parser.error("No completed incoming-class runs found.")
    for (level, seed), run in runs.items():
        config = run["config"]
        if config["seed"] != seed or float(config["replay_fraction"]) != 0.05:
            raise ValueError(f"{level}, seed {seed}: unexpected seed or replay fraction in run_config.json.")

    summarise("incoming_classes", levels, runs, args.output_dir,
              "Incoming CWEs in the update", "Number of incoming classes (5% replay)")
    output = args.output_dir
    with (output / "candidates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["level", "candidate", "incoming_cwes"])
        writer.writeheader()
        writer.writerows(info)
    # Change-level risk: does a higher mean pre-update RCM go with a higher flip rate?
    all_runs = list(runs.values())
    by_level = [(mean(runs[(l, s)]["mean_rcm"] for s in args.seeds if (l, s) in runs),
                 mean(runs[(l, s)]["flip_rate"] for s in args.seeds if (l, s) in runs))
                for l in levels if any((l, s) in runs for s in args.seeds)]
    correlation = {
        "all_runs": tau([r["mean_rcm"] for r in all_runs], [r["flip_rate"] for r in all_runs]),
        "level_means": tau([x for x, _ in by_level], [y for _, y in by_level]),
    }
    (output / "change_correlation.json").write_text(json.dumps(correlation, indent=2) + "\n",
                                                    encoding="utf-8")
    print(f"Kendall tau-b, mean RCM vs flip rate: {correlation}")
    print(f"Saved comparison to {output}")


if __name__ == "__main__":
    main()
