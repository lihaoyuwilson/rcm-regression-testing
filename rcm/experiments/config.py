"""Resolved configuration and deduplicated, reviewable condition planning."""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal, ROUND_HALF_UP

STRATEGIES = ("replay_continuation", "full_data_continuation", "fresh_training")
BUDGETS = [1, 2, 5, 10, 15, 20, 30, 50, 100]
TRAINING = dict(epochs=3, max_steps=-1, batch_size=8, grad_accum=2, max_length=256,
                learning_rate=2e-5, weight_decay=0.01, warmup_ratio=0.0,
                precision="fp32", gradient_checkpointing=False, save_steps=100,
                logging_steps=10, save_total_limit=2)
DEFAULT = dict(output_dir="outputs/experiment_suite", prepared_data_dir=None,
               v0_checkpoint=None, pretrained_model="markusbayer/CySecBERT",
               source_csv=None, years=[2022, 2023, 2024, 2025], old_count=25,
               pool_count=22, data_split_seed=42, v0_seed=42, subset_seed=None,
               replay_seed=42, update_seeds=[43, 44, 45], replay_fraction=0.05,
               incoming_counts=None, incoming_percentages=[10, 20, 30],
               reference_count=22, strategies=list(STRATEGIES),
               sweep_strategy="replay_continuation", incoming_train_budget=None,
               incoming_sample_seed=42, bootstrap_seed=3407, bootstrap_repetitions=500,
               budgets=BUDGETS, scoring_batch_size=16, scoring_max_length=256,
               tokenizer_settings={"use_fast": True}, device="auto", smoke=False,
               training={"default": TRAINING, "v0": {},
                         "fresh_training": {"epochs": 10}})


def merge(base, override):
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def resolve_config(raw):
    unknown = set(raw) - set(DEFAULT)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    cfg = merge(DEFAULT, raw)
    for key in ("old_count", "pool_count", "reference_count", "scoring_batch_size",
                "scoring_max_length"):
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool) or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["old_count"] < 2:
        raise ValueError("Softmax margin requires at least two old classes")
    if not cfg["update_seeds"] or not cfg["strategies"]:
        raise ValueError("Seeds and strategies must be nonempty")
    if any(s not in STRATEGIES for s in cfg["strategies"]):
        raise ValueError("Unknown training strategy")
    if cfg["sweep_strategy"] not in STRATEGIES:
        raise ValueError("Unknown sweep strategy")
    if not 0 < cfg["replay_fraction"] <= 1:
        raise ValueError("Replay fraction must be in (0,1]")
    if cfg["bootstrap_repetitions"] < 0:
        raise ValueError("Bootstrap repetitions must be nonnegative")
    if not cfg["budgets"] or any(not 0 < b <= 100 for b in cfg["budgets"]):
        raise ValueError("Budgets must lie in (0,100]")
    cfg["budgets"] = sorted(set(cfg["budgets"]) | {5, 10})
    cfg["update_seeds"] = list(dict.fromkeys(cfg["update_seeds"]))
    for seed_key in ("data_split_seed", "v0_seed", "replay_seed", "incoming_sample_seed", "bootstrap_seed"):
        if not isinstance(cfg[seed_key], int):
            raise ValueError(f"{seed_key} must be an integer")
    if any(not isinstance(s, int) for s in cfg["update_seeds"]):
        raise ValueError("Update seeds must be integers")
    if cfg["subset_seed"] is not None and not isinstance(cfg["subset_seed"], int):
        raise ValueError("subset_seed must be null or an integer")
    if cfg["incoming_train_budget"] is not None and (
            not isinstance(cfg["incoming_train_budget"], int) or cfg["incoming_train_budget"] < 1):
        raise ValueError("Incoming training budget must be a positive integer")
    allowed_training = set(STRATEGIES) | {"default", "v0"}
    if set(cfg["training"]) - allowed_training:
        raise ValueError("Unknown training configuration group")
    for strategy in (*STRATEGIES, "v0"):
        settings = training_settings(cfg, strategy)
        if set(settings) - set(TRAINING):
            raise ValueError(f"Unknown training setting for {strategy}")
        if any(settings[k] < 1 for k in ("batch_size", "grad_accum", "save_steps", "logging_steps", "save_total_limit")):
            raise ValueError("Training batch/checkpoint settings must be positive")
        if settings["epochs"] <= 0 or settings["max_length"] < 8 or settings["learning_rate"] <= 0:
            raise ValueError("Invalid training schedule")
        if settings["precision"] not in ("fp32", "fp16", "bf16"):
            raise ValueError("precision must be fp32, fp16, or bf16")
    if cfg["device"] not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("device must be auto, cpu, cuda, or mps")
    return cfg


def training_settings(cfg, strategy):
    return merge(cfg["training"]["default"], cfg["training"].get(strategy, {}))


def count_specs(old_count, pool_count, *, counts=None, percentages=(10, 20, 30)):
    """Round percentage * ORIGINAL count half up (2.5→3), never final size."""
    specs = []
    values = [(None, c) for c in counts] if counts is not None else [
        (p, int((Decimal(str(p)) * old_count / 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP)))
        for p in percentages]
    for requested, count in values:
        if requested is not None and not requested > 0:
            raise ValueError("Requested percentage must be positive")
        if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= pool_count:
            raise ValueError(f"Incoming count {count} outside available pool 1..{pool_count}")
        specs.append(dict(incoming_count=count, requested_percentage=requested,
                          actual_percentage=100 * count / old_count))
    if not specs:
        raise ValueError("At least one incoming count required")
    return specs


def plan_conditions(cfg, profile, old_count=None, pool_count=None):
    if profile not in ("training_comparison", "class_sweep", "all", "full_factorial", "smoke"):
        raise ValueError(f"Unknown profile {profile}")
    old_count = old_count or cfg["old_count"]
    pool_count = pool_count or cfg["pool_count"]
    specs = count_specs(old_count, pool_count, counts=cfg["incoming_counts"],
                        percentages=cfg["incoming_percentages"])
    reference = count_specs(old_count, pool_count, counts=[cfg["reference_count"]])[0]
    result = {}

    def add(spec, strategies, origin):
        for strategy in strategies:
            for seed in cfg["update_seeds"]:
                key = (spec["incoming_count"], strategy, seed)
                if key not in result:
                    result[key] = {**spec, "strategy": strategy, "update_seed": seed,
                                   "profiles": [], "control": "fixed_incoming_budget" if cfg["incoming_train_budget"] else "natural_distribution"}
                if origin not in result[key]["profiles"]:
                    result[key]["profiles"].append(origin)
                if spec["requested_percentage"] is not None:
                    result[key]["requested_percentage"] = spec["requested_percentage"]
    if profile in ("training_comparison", "all"):
        add(reference, cfg["strategies"], "training_comparison")
    if profile in ("class_sweep", "all"):
        # The reference is a dependency, reused from the comparison when present.
        for spec in [*specs, reference]:
            if cfg["sweep_strategy"] in cfg["strategies"]:
                add(spec, [cfg["sweep_strategy"]], "class_sweep")
    if profile in ("full_factorial", "smoke"):
        for spec in [*specs, reference]:
            add(spec, cfg["strategies"], profile)
    return list(result.values())
