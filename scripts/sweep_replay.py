"""Run the replay-fraction sweep (1, 2.5, 5, 10%), seed 42 by default."""

import argparse
import subprocess
import sys
from pathlib import Path

from rcm.workflows.rq3_runs import REPLAY_FRACTIONS, SWEEP_SEEDS, replay_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SWEEP_SEEDS))
    parser.add_argument("--fractions", nargs="+", default=list(REPLAY_FRACTIONS))
    parser.add_argument("--plan", action="store_true", help="Print the runs and exit.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for seed in args.seeds:
        for fraction in args.fractions:
            output = root / replay_dir(seed, fraction)
            done = (output / "summary.json").is_file()
            print(f"seed {seed}, replay {float(fraction):.1%}: {output.relative_to(root)}"
                  f"{' (done)' if done else ''}", flush=True)
            if args.plan or done:
                continue
            subprocess.run(
                [sys.executable, "-m", "scripts.train", "--stage", "update",
                 "--seed", str(seed), "--replay-fraction", fraction, "--output-dir", str(output)],
                cwd=root, check=True,
            )


if __name__ == "__main__":
    main()
