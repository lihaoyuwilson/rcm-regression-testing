"""Discover and verify the saved inputs for the final, matched ranking study."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd

from rcm.experiments.artifacts import digest, file_hash, read_json
from rcm.experiments.data import load_prepared

from .artifacts import STRATEGIES, checked_path, load_run, read_frozen_examples, require
from .variant_pipeline import ROOT_FILES, RUN_FILES, cache_paths

REPLAY, FULL, FRESH = STRATEGIES
SEEDS = (43, 44, 45)
COUNTS = (3, 5, 8, 22)
MATRIX = {"class_sweep": COUNTS, "strategy_comparison": STRATEGIES}
BASE_COLUMNS = ("cve_id", "cwe_id", "true_label", "original_label", "old_prediction",
                "old_prediction_cwe", "old_correct", "eligible", "softmax_margin_risk", "own_similarity")


@dataclass(frozen=True)
class Condition:
    incoming_count: int
    strategy: str
    seed: int

    @property
    def key(self):
        return f"{self.incoming_count}:{self.strategy}:{self.seed}"

    @property
    def prefix(self):
        return f"c{self.incoming_count:02d}-{self.strategy}-seed{self.seed}-"


def plan_conditions(matrix=MATRIX, seeds=SEEDS):
    require(set(matrix) == set(MATRIX) and all(tuple(matrix[key]) == values for key, values in MATRIX.items()),
            f"Use the fixed class sweep and strategy matrix: {MATRIX}")
    require(tuple(seeds) == SEEDS and all(type(seed) is int for seed in seeds), f"Use saved seeds {SEEDS}")
    sweep = [Condition(count, REPLAY, seed) for count in COUNTS for seed in seeds]
    strategies = [Condition(22, strategy, seed) for strategy in STRATEGIES for seed in seeds]
    return list(dict.fromkeys(sweep + strategies))


class InputError(ValueError):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


class Inventory:
    def __init__(self, root):
        self.root = root
        self.files = {}

    def missing(self, paths):
        missing = []
        for path in paths:
            relative = path.relative_to(self.root)
            checked_path(self.root, relative)
            available = path.is_file()
            self.files[str(relative)] = "available" if available else "unavailable"
            if not available:
                missing.append(str(path))
        return missing

    def require(self, paths):
        missing = self.missing(paths)
        if missing:
            raise InputError("unavailable", "Missing required artifacts:\n" + "\n".join(missing))

    def json(self, path):
        self.require([path])
        try:
            value = read_json(path)
            require(isinstance(value, dict), "Expected a JSON object")
            return value
        except (ValueError, OSError) as exc:
            raise InputError("incompatible", f"{path}: {exc}") from exc


def discover(root, plan, overrides, inventory, output):
    """Report all required conditions, even when some candidates are absent or corrupt."""
    suite_path = root / "suite_status.json"
    suite_error = None
    try:
        suite = inventory.json(suite_path)
        listed = suite.get("run_directories", [])
        require(isinstance(listed, list) and all(isinstance(path, str) for path in listed),
                f"Invalid run directory list: {suite_path}")
    except ValueError as exc:
        suite, listed, suite_error = {}, [], exc
    valid_keys = {c.key for c in plan}
    require(isinstance(overrides, dict) and set(overrides) <= valid_keys and
            all(isinstance(v, str) and v not in ("", ".", "..") and Path(v).name == v for v in overrides.values()),
            'Overrides must map "count:strategy:seed" to an exact run directory basename')
    candidates = {condition: {} for condition in plan}
    runs_path = checked_path(root, "runs")
    directories = {p.name for p in runs_path.glob("*") if p.is_dir()}
    directories.update(Path(p).name for p in listed)
    directories.update(overrides.values())
    for name in sorted(directories):
        directory = root / "runs" / name
        matching_name = next((c for c in plan if name.startswith(c.prefix) or overrides.get(c.key) == name), None)
        path = directory / "identity.json"
        if not path.is_file() and matching_name is None:
            continue
        try:
            identity = inventory.json(path)
            config = identity["config"]
            key = Condition(config["incoming_count"], config["strategy"], config["update_seed"])
            if key not in candidates and matching_name is None:
                continue
            require(type(key.incoming_count) is int and type(key.seed) is int, "Count and seed must be integers")
            require(identity.get("schema") == 1 and identity.get("identity") == digest(dict(schema=1, config=config)),
                    "Invalid run identity")
            require(matching_name is None or matching_name == key, "Run identity does not match directory or override condition")
            candidates[key][directory] = (identity, None)
        except (KeyError, TypeError, ValueError) as exc:
            if matching_name is not None:
                kind = getattr(exc, "kind", "incompatible")
                candidates[matching_name][directory] = (None, (kind, f"{path}: {exc}"))

    rows, selected, issues = [], {}, []
    if suite_error:
        issues.append((getattr(suite_error, "kind", "incompatible"), str(suite_error)))
    for condition, choices in candidates.items():
        override = overrides.get(condition.key)
        if override:
            target = root / "runs" / override
            choices = {target: choices.get(target, (None, ("incompatible", f"Override identity differs: {target / 'identity.json'}")))}
        ambiguous = len(choices) > 1
        if not choices:
            expected = root / "runs" / f"{condition.prefix}<config-hash>"
            choices = {expected: (None, ("unavailable", f"No matching run at {expected}"))}
        for directory, (identity, error) in choices.items():
            paths = [directory / filename for filename in RUN_FILES]
            try:
                missing = inventory.missing(paths)
                if error is None:
                    error = ("unavailable", ", ".join(missing)) if missing else None
            except ValueError as exc:
                error = ("incompatible", str(exc))
            if ambiguous:
                detail = f"Ambiguous required run; candidate {directory}"
                error = ("ambiguous", detail if error is None else f"{detail} ({error[1]})")
            state, message = error or ("available", "")
            rows.append(dict(incoming_count=condition.incoming_count, strategy=condition.strategy, seed=condition.seed,
                             status=state, completion_marker=paths[-1].is_file(), directory=str(directory), detail=message))
            if error:
                issues.append((state, f"{condition.key}: {message}"))
            else:
                selected[condition] = (directory, identity)
    table = pd.DataFrame(rows)
    table.to_csv(output / "discovered_runs.csv", index=False)
    print("Discovery of saved V1 runs\n" + table.to_string(index=False), flush=True)
    if issues:
        kinds = ", ".join(sorted({kind for kind, _ in issues}))
        raise InputError(kinds, "\n".join(message for _, message in issues))
    return suite, selected


def load_runs(root, suite, selected, allow_fixture, inventory, sources):
    inventory.require([root / name for name in (*ROOT_FILES, "replay.json")])
    metadata = {name: inventory.json(root / name) for name in ROOT_FILES}
    sources["root_sha256"] = {name: file_hash(root / name) for name in (*ROOT_FILES, "replay.json")}
    cfg, v0 = metadata["resolved_config.json"], metadata["v0_identity.json"]
    synthetic = suite.get("profile") == "synthetic_artifacts"
    require(not synthetic or (allow_fixture and cfg.get("integration_check_only") is True),
            f"Synthetic fixtures require explicit fixture mode: {root}")
    require(not allow_fixture or synthetic, f"Fixture mode accepts only synthetic saved artifacts: {root}")
    require(synthetic or not (cfg.get("smoke") or cfg.get("integration_check_only") or
                              suite.get("profile") == "smoke" or "smoke" in root.parts),
            f"Smoke/integration artifacts rejected: {root}")
    identity = v0.get("identity")
    require(isinstance(identity, dict) and {"sha256", "files"} <= set(identity) and
            identity["sha256"] == digest(identity["files"]) and isinstance(v0.get("old_mapping"), dict),
            f"Invalid V0 identity: {root / 'v0_identity.json'}")
    runs = {}
    sources["runs"] = {}
    failures = []
    for condition, (directory, identity) in selected.items():
        try:
            run = load_run(directory, identity, condition.incoming_count, synthetic)
            require(synthetic or not (run.config.get("smoke") or run.metrics.get("smoke")), "Smoke run rejected")
            run.frame = read_frozen_examples(run)
            runs[condition] = run
            sources["runs"][condition.key] = dict(
                directory=str(directory.relative_to(root)), identity=identity["identity"],
                sha256={name: file_hash(directory / name) for name in RUN_FILES},
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures.append(f"{condition.key} ({directory}): {exc}")
    if failures:
        raise InputError("incompatible", "\n".join(failures))
    return runs, v0


def validate_matched_runs(runs, v0):
    """All run context is shared except the two intended count-specific fields."""
    frozen_by_count, training_by_strategy = {}, {}
    base = next(iter(runs.values()))
    variable = {"active_mapping", "score_identity"}
    base_context = {k: v for k, v in base.config["context"].items() if k not in variable}
    required = {"v0", "data", "pretrained", "code", "dependencies", "scoring_max_length", "tokenizer_settings", "replay_ids"}
    require(required <= set(base_context), f"Missing run provenance: {base.directory / 'identity.json'}")
    for condition, run in runs.items():
        path = run.directory / "identity.json"
        context = run.config["context"]
        require(context["v0"] == v0["identity"], f"{condition.key}: Incompatible V0 checkpoint at {path}")
        fixed = {k: v for k, v in context.items() if k not in variable}
        differing = sorted(k for k in set(fixed) | set(base_context) if k not in fixed or k not in base_context
                           or fixed[k] != base_context[k])
        require(not differing, f"{condition.key}: Incompatible {differing} provenance at {path}")
        old_mapping = {c: run.manifest["cwe_to_active_id"][c] for c in run.manifest["old_cwes"]}
        require(old_mapping == v0["old_mapping"] and run.manifest["old_cwes"] == base.manifest["old_cwes"],
                f"{condition.key}: Incompatible old class identities at {run.directory / 'active_manifest.json'}")
        require(run.frame[list(BASE_COLUMNS)].equals(base.frame[list(BASE_COLUMNS)]),
                f"{condition.key}: Incompatible old cohort or V0 scores at {run.directory / 'old_test_regressions.csv'}")
        reference = frozen_by_count.setdefault(condition.incoming_count, run)
        require(run.manifest == reference.manifest and run.metrics["score_identity"] == reference.metrics["score_identity"],
                f"{condition.key}: Different frozen score inputs within count at {path}")
        require(run.frame.equals(reference.frame),
                f"{condition.key}: Different frozen scores within count at {run.directory / 'old_test_regressions.csv'}")
        settings = {k: v for k, v in run.config.items() if k not in ("incoming_count", "update_seed", "context")}
        require(isinstance(settings.get("training"), dict) and bool(settings["training"]) and settings.get("device"),
                f"{condition.key}: Missing training/device provenance at {path}")
        require(settings == training_by_strategy.setdefault(run.strategy, settings),
                f"{condition.key}: Incompatible {run.strategy} training or evaluation settings at {path}")
    print("Matched run checks passed for the V0 cohort, split provenance, replay and within-strategy settings", flush=True)
    return frozen_by_count, base_context


def read_snapshot(root, context, v0, inventory, sources):
    """Use split snapshots to prove training membership and check saved replay provenance."""
    data = context["data"]
    names = ("manifest.json", "train.csv", "val.csv", "test.csv")
    require(set(data) == set(names) and all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in data.values()),
            "Invalid prepared-split fingerprints in run identities")
    directory = root / "data_manifests" / digest(data)
    inventory.require([directory / name for name in (*names, "fingerprints.json")])
    require(inventory.json(directory / "fingerprints.json") == data, f"Split fingerprint metadata differs: {directory}")
    for name in names:
        require(file_hash(directory / name) == data[name], f"Split snapshot checksum mismatch: {directory / name}")
    try:
        manifest, splits, _ = load_prepared(directory)
    except (ValueError, OSError, KeyError) as exc:
        raise InputError("incompatible", f"{directory}: {exc}") from exc
    require({c: int(manifest["label_to_id"][c]) for c in manifest["old_cwes"]} == v0["old_mapping"],
            f"Old split labels differ from V0: {directory / 'manifest.json'}")
    replay = inventory.json(root / "replay.json")
    ids = context["replay_ids"]
    require(bool(ids) and ids == replay["sample_ids"] and len(set(ids)) == len(ids) and
            set(ids) <= {row["cve_id"] for row in splits["train"]["old"]},
            f"Replay IDs differ from the saved old-training buffer: {root / 'replay.json'}")
    require(replay["selection"] == "global_random" and replay["identity"] == digest(dict(
        rows=splits["train"]["old"], fraction=replay["fraction"], seed=replay["seed"], selection=replay["selection"])),
        f"Replay provenance mismatch: {root / 'replay.json'}")
    sources["split_snapshot"] = dict(directory=str(directory.relative_to(root)), sha256=data,
                                      fingerprints_sha256=file_hash(directory / "fingerprints.json"))
    sources["replay_ids_sha256"] = digest(ids)
    return manifest, splits


def validate_training_inputs(run, prepared, splits, meta, root):
    manifest = run.manifest
    where = run.directory / "active_manifest.json"
    new = set(manifest["incoming_cwes"])
    require(manifest["control"] == "natural_distribution", f"Expected natural-distribution sweep: {where}")
    require(new <= set(prepared["incoming_cwes"]) and manifest["old_cwes"] == prepared["old_cwes"], f"Unexpected active CWEs: {where}")
    require(all(manifest["active_to_original"][str(active)] == int(prepared["label_to_id"][cwe])
                for cwe, active in manifest["cwe_to_active_id"].items()), f"Active mapping disagrees with original labels: {where}")
    selected = [row for row in splits["train"]["new"] if row["cwe_id"] in new]
    require(set(manifest["incoming_train_ids"]) == {row["cve_id"] for row in selected},
            f"Manifest must select exactly the active incoming training IDs: {where}")
    for split, phases in splits.items():
        incoming = [row for row in phases["new"] if row["cwe_id"] in new]
        require(manifest["split_counts"][split] == dict(old=len(phases["old"]), new=len(incoming)) and
                manifest["class_frequencies"][split] == dict(Counter(row["cwe_id"] for row in phases["old"] + incoming)),
                f"Active {split} support disagrees with split snapshot: {where}")
    for kind, split, phase in (("old_train", "train", "old"), ("incoming_train", "train", "new"),
                               ("old_test", "test", "old")):
        saved = meta[kind]["key"]["rows"]
        expected = {row["cve_id"]: row for row in splits[split][phase]}
        by_id = {row["cve_id"]: row for row in saved}
        required = {row["cve_id"] for row in selected} if kind == "incoming_train" else set(expected)
        require(required <= set(by_id) <= set(expected) and all(row == expected[cve] for cve, row in by_id.items()),
                f"Wrong {split}/{phase} rows: {cache_paths(root, meta[kind]['identity'])[0]}")
    return {cwe: {row["cve_id"] for row in selected if row["cwe_id"] == cwe} for cwe in sorted(new)}


def inspect_caches(root, bases, inventory, output):
    """Check all referenced files before constructing any scores."""
    rows, issues = [], []
    for count, run in bases.items():
        ids = {"subset_scores": run.metrics["score_identity"]}
        try:
            path, _ = cache_paths(root, ids["subset_scores"])
            frozen = inventory.json(path)["key"]["frozen"]
            require(set(frozen) == {"old_train", "incoming_train", "old_test"}, f"Invalid frozen references: {path}")
            ids.update(frozen)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            issues.append((getattr(exc, "kind", "incompatible"), f"c{count} ({run.directory / 'metrics.json'}): {exc}"))
        for kind, identity in ids.items():
            try:
                paths = cache_paths(root, identity)
                missing = inventory.missing(paths)
                for path in paths:
                    rows.append(dict(incoming_count=count, kind=kind, identity=identity, path=str(path),
                                     status="unavailable" if str(path) in missing else "available"))
                issues.extend(("unavailable", f"c{count} {kind}: {path}") for path in missing)
            except (TypeError, ValueError) as exc:
                issues.append(("incompatible", f"c{count} {kind} ({run.directory / 'metrics.json'}): {exc}"))
    table = pd.DataFrame(rows, columns=["incoming_count", "kind", "identity", "path", "status"])
    table.to_csv(output / "discovered_caches.csv", index=False)
    print("Availability of frozen score and embedding caches\n" + table.to_string(index=False), flush=True)
    if issues:
        raise InputError(", ".join(sorted({kind for kind, _ in issues})),
                         "\n".join(dict.fromkeys(message for _, message in issues)))
