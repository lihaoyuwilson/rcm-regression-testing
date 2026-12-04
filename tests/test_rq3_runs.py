from pathlib import Path

from rcm.workflows.rq3_runs import (
    REPLAY_FRACTIONS, SEEDS, STRATEGIES, SWEEP_SEEDS, incoming_update_dir, replay_dir, strategy_dir, update_dir,
)


def test_seeds_and_base_cell_are_shared():
    assert SEEDS == (0, 21, 42)
    assert SWEEP_SEEDS == (42,)
    for seed in SEEDS:
        assert replay_dir(seed, "0.05") == update_dir(seed) == strategy_dir(seed, "replay_continuation")


def test_existing_seed42_run_names_are_kept():
    names = [replay_dir(42, f).name for f in REPLAY_FRACTIONS]
    assert names == ["update_seed42_replay_1pct", "update_seed42_replay_2p5pct",
                     "update_seed42", "update_seed42_replay_10pct"]
    assert incoming_update_dir(Path("outputs/incoming_5_subsetseed42_1"), 42).name == "update"
    assert incoming_update_dir(Path("outputs/incoming_5_subsetseed42_1"), 0).name == "update_seed0"


def test_strategies_differ_only_in_init_replay_and_epochs():
    assert STRATEGIES["full_data_continuation"] == ("v0", "1.0", "3")
    assert STRATEGIES["fresh_training"] == ("pretrained", "1.0", "10")
    dirs = {strategy_dir(0, s) for s in STRATEGIES}
    assert len(dirs) == 3
