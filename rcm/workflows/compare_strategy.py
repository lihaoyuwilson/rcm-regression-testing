"""Compare training strategies at 22 incoming classes (seed 42 by default).

replay_continuation (V0 + 5% replay), full_data_continuation (V0 + all data)
and fresh_training (pretrained encoder + all data, 10 epochs).
"""

import argparse
from pathlib import Path

from rcm.workflows.rq3_compare import evaluate_run, summarise
from rcm.workflows.rq3_runs import STRATEGIES, SWEEP_SEEDS, strategy_dir

LABELS = {"replay_continuation": "Replay (5%)", "full_data_continuation": "Full data",
          "fresh_training": "Fresh"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SWEEP_SEEDS))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/rq3_strategy_comparison"))
    args = parser.parse_args()
    levels = [LABELS[s] for s in STRATEGIES]
    runs = {}
    for strategy in STRATEGIES:
        for seed in args.seeds:
            run = strategy_dir(seed, strategy)
            if (run / "summary.json").is_file():
                runs[(LABELS[strategy], seed)] = evaluate_run(run)
            else:
                print(f"Missing: {run}")
    if not runs:
        parser.error("No completed strategy runs found.")
    summarise("strategy", levels, runs, args.output_dir,
              "Training strategy", "Training strategy (22 incoming classes)")
    print(f"Saved comparison to {args.output_dir}")


if __name__ == "__main__":
    main()
