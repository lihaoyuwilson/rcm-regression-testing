"""Compare the replay-fraction sweep (1, 2.5, 5, 10%) (seed 42 by default)."""

import argparse
from pathlib import Path

from rcm.workflows.rq3_compare import evaluate_run, summarise
from rcm.workflows.rq3_runs import REPLAY_FRACTIONS, SWEEP_SEEDS, replay_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SWEEP_SEEDS))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/rq3_replay_comparison"))
    args = parser.parse_args()
    levels = [f"{100 * float(f):g}%" for f in REPLAY_FRACTIONS]
    runs = {}
    for fraction, level in zip(REPLAY_FRACTIONS, levels):
        for seed in args.seeds:
            run = replay_dir(seed, fraction)
            if (run / "summary.json").is_file():
                runs[(level, seed)] = evaluate_run(run)
            else:
                print(f"Missing: {run}")
    if not runs:
        parser.error("No completed replay runs found.")
    summarise("replay_fraction", levels, runs, args.output_dir,
              "Old training data replayed", "Replay fraction (22 incoming classes)")
    print(f"Saved comparison to {args.output_dir}")


if __name__ == "__main__":
    main()
