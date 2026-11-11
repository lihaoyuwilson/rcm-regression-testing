"""Public experiment-suite runner; original stage commands remain unchanged."""
from __future__ import annotations

import argparse

from rcm.experiments.artifacts import read_json
from rcm.experiments.suite import run_suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment_suite.json")
    parser.add_argument("--profile", choices=("training_comparison", "class_sweep", "all", "full_factorial", "smoke"), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--output-dir")
    parser.add_argument("--strategies", nargs="+")
    parser.add_argument("--counts", nargs="+", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    cfg = read_json(args.config)
    for argument, key in ((args.output_dir, "output_dir"), (args.strategies, "strategies"),
                          (args.counts, "incoming_counts"), (args.seeds, "update_seeds")):
        if argument is not None:
            cfg[key] = argument
    run_suite(cfg, profile=args.profile, resume=args.resume, plan_only=args.plan_only)


if __name__ == "__main__":
    main()
