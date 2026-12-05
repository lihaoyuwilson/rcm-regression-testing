"""Experiment configuration and the list of runs it implies.

Each run varies one factor from the base cell (seed 42, all 22 incoming
classes, 5% replay, continuation from V0). Runs shared by several factors (the
base cell) are trained once. Run folders keep the names earlier versions of
the project used, so finished runs are reused, never retrained.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CONFIG = Path("configs/experiments.json")


def load(path=DEFAULT_CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Run:
    seed: int
    incoming: int
    replay_fraction: float
    strategy: str
    directory: Path
    data_dir: Path
    preupdate_dir: Path
    factors: tuple = field(default=(), compare=False)   # which factors this run belongs to

    @property
    def done(self):
        return (self.directory / "summary.json").is_file()


def _pct_tag(fraction):
    return f"{100 * float(fraction):g}".replace(".", "p")


def incoming_subset(manifest, size, subset_seed):
    """The incoming CWEs for a k-class update: one random subset per size, as in Felix's sweep."""
    incoming = list(manifest["incoming_cwes"])
    if size == len(incoming):
        return incoming
    rng = random.Random(f"{subset_seed}:{size}")
    sampled = frozenset(rng.sample(incoming, size))
    return [cwe for cwe in incoming if cwe in sampled]


def run_for(cfg, seed, incoming, replay_fraction, strategy):
    out = Path(cfg["outputs"])
    full = cfg["data"]["incoming_classes"]
    base_data, base_scores = Path(cfg["data"]["prepared_dir"]), out / f"preupdate_seed{cfg['v0']['seed']}"
    if incoming != full:
        if strategy != "replay_continuation" or float(replay_fraction) != 0.05:
            raise ValueError("Class subsets are only defined for 5% replay continuation")
        candidate = out / f"incoming_{incoming}_subsetseed{cfg['subset_seed']}_1"
        directory = candidate / ("update" if seed == 42 else f"update_seed{seed}")
        return Run(seed, incoming, replay_fraction, strategy, directory, candidate / "data", candidate / "preupdate")
    if strategy == "replay_continuation":
        name = f"update_seed{seed}" if float(replay_fraction) == 0.05 else \
            f"update_seed{seed}_replay_{_pct_tag(replay_fraction)}pct"
    else:
        if float(replay_fraction) != cfg["strategies"][strategy]["replay_fraction"]:
            raise ValueError(f"{strategy} uses its own replay fraction")
        name = f"update_seed{seed}_" + {"full_data_continuation": "full_data", "fresh_training": "fresh"}[strategy]
    return Run(seed, incoming, replay_fraction, strategy, out / name, base_data, base_scores)


def plan(cfg):
    """All runs, deduplicated, each tagged with the factors it belongs to."""
    base = cfg["base"]
    cells = {}

    def add(factor, seed=base["seed"], incoming=base["incoming"], replay=base["replay_fraction"],
            strategy=base["strategy"]):
        if strategy != "replay_continuation":
            replay = cfg["strategies"][strategy]["replay_fraction"]
        run = run_for(cfg, seed, incoming, replay, strategy)
        key = run.directory
        previous = cells.get(key)
        cells[key] = Run(**{**run.__dict__, "factors": (*(previous.factors if previous else ()), factor)})

    for seed in cfg["factors"]["seed"]:
        add("seed", seed=seed)
    for fraction in cfg["factors"]["replay_fraction"]:
        add("replay_fraction", replay=fraction)
    for size in cfg["factors"]["incoming"]:
        add("incoming", incoming=size)
    for strategy in cfg["factors"]["strategy"]:
        add("strategy", strategy=strategy)
    return list(cells.values())


def level(run, factor):
    """The value of `factor` for this run, as shown in tables."""
    return {"seed": run.seed, "replay_fraction": f"{100 * run.replay_fraction:g}%",
            "incoming": run.incoming, "strategy": run.strategy}[factor]
