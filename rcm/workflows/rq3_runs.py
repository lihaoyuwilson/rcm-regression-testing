"""Run layout shared by the RQ3 sweeps and their comparisons.

Every RQ3 factor uses the same update seeds (Felix's 0, 21 and 42) and the
same training recipe as the seed-42 core update. Only the factor itself
changes: replay fraction, number of incoming classes, or training strategy.
"""
from pathlib import Path

SEEDS = (0, 21, 42)
REPLAY_FRACTIONS = ("0.01", "0.025", "0.05", "0.10")
INCOMING_SIZES = (3, 5, 8, 10, 15, 18)
SUBSET_SEED = 42
STRATEGIES = {
    # name: (init, replay fraction, epochs)
    "replay_continuation": ("v0", "0.05", "3"),
    "full_data_continuation": ("v0", "1.0", "3"),
    "fresh_training": ("pretrained", "1.0", "10"),
}
OUTPUTS = Path("outputs")


def update_dir(seed, outputs=OUTPUTS):
    """The base cell: 22 incoming classes, 5% replay, continuation from V0."""
    return outputs / f"update_seed{seed}"


def replay_dir(seed, fraction, outputs=OUTPUTS):
    if float(fraction) == 0.05:
        return update_dir(seed, outputs)
    tag = f"{100 * float(fraction):g}".replace(".", "p")
    return outputs / f"update_seed{seed}_replay_{tag}pct"


def strategy_dir(seed, strategy, outputs=OUTPUTS):
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")
    if strategy == "replay_continuation":
        return update_dir(seed, outputs)
    suffix = {"full_data_continuation": "full_data", "fresh_training": "fresh"}[strategy]
    return outputs / f"update_seed{seed}_{suffix}"


def incoming_update_dir(candidate, seed):
    """Seed 42 keeps the original `update/` folder so earlier runs are reused."""
    return candidate / ("update" if seed == 42 else f"update_seed{seed}")
