"""Run the seed-42 replay budget sweep."""

import subprocess
import sys
from pathlib import Path


RUNS = {
    "update_seed42_replay_1pct": "0.01",
    "update_seed42_replay_2p5pct": "0.025",
    "update_seed42": "0.05",
    "update_seed42_replay_10pct": "0.10",
}


def main():
    root = Path(__file__).resolve().parents[1]
    for name, fraction in RUNS.items():
        output = root / "outputs" / name
        if (output / "summary.json").is_file():
            print(f"Skipping completed run: {name}", flush=True)
            continue
        subprocess.run(
            [sys.executable, "-m", "scripts.train", "--stage", "update",
             "--seed", "42", "--replay-fraction", fraction, "--output-dir", str(output)],
            cwd=root,
            check=True,
        )


if __name__ == "__main__":
    main()
