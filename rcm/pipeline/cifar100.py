"""RQ3 generalization: Leo's CIFAR-100 experiment (ResNet-18, 90 -> 100 classes).

A different domain and model, so it keeps its own code in cifar100_feasibility/.
This stage runs its phases for seeds 0, 1, 2 (skipping finished seeds) with the current Python and copies
the summary and per-seed results into results/pipeline/rq3/generalization_cifar100/,
then refreshes the RQ3 README if the update runs have been evaluated.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("cifar100_feasibility")
SEEDS = (0, 1, 2)


def run(cfg, seeds=SEEDS):
    for seed in seeds:
        if (ROOT / "outputs" / f"seed_{seed}" / "results.json").is_file():
            print(f"CIFAR-100 seed {seed} already finished.")
            continue
        for script in ("train_base.py", "update.py", "extract.py", "analyze.py"):
            extra = ["--track_epochs"] if script == "update.py" else []
            subprocess.run([sys.executable, f"src/{script}", "--seed", str(seed), *extra], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "src/analyze.py", "--aggregate", "--seeds", ",".join(map(str, seeds))],
                   cwd=ROOT, check=True)
    out = Path(cfg["results"]) / "rq3" / "generalization_cifar100"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "outputs" / "summary.md", out / "README.md")
    for seed in seeds:
        src = ROOT / "outputs" / f"seed_{seed}"
        dst = out / f"seed_{seed}"
        dst.mkdir(exist_ok=True)
        if (src / "results.json").is_file():
            shutil.copy(src / "results.json", dst / "results.json")
        if (src / "figures").is_dir():
            shutil.copytree(src / "figures", dst / "figures", dirs_exist_ok=True)
