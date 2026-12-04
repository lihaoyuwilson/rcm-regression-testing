"""Run the training-strategy comparison at 22 incoming classes (seed 42 by default).

replay_continuation    V0 + 5% random old replay + all new data, 3 epochs (the base cell)
full_data_continuation V0 + all old and new training data, 3 epochs
fresh_training         original pretrained encoder + all training data, 10 epochs

Same recipe as the core update otherwise (fp32, batch 8 x 2). Runs resume from
their last epoch checkpoint if interrupted.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from rcm.workflows.rq3_runs import STRATEGIES, SWEEP_SEEDS, strategy_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SWEEP_SEEDS))
    parser.add_argument("--strategies", nargs="+", choices=list(STRATEGIES), default=list(STRATEGIES))
    parser.add_argument("--plan", action="store_true", help="Print the runs and exit.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for strategy in args.strategies:
        init, fraction, epochs = STRATEGIES[strategy]
        for seed in args.seeds:
            output = root / strategy_dir(seed, strategy)
            done = (output / "summary.json").is_file()
            print(f"{strategy}, seed {seed}: {output.relative_to(root)}{' (done)' if done else ''}",
                  flush=True)
            if args.plan or done:
                continue
            command = [sys.executable, "-m", "scripts.train", "--stage", "update",
                       "--seed", str(seed), "--replay-fraction", fraction, "--epochs", epochs,
                       "--init", init, "--output-dir", str(output)]
            if any((output / "trainer").glob("checkpoint-*")):
                command.append("--resume")
            subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    main()
