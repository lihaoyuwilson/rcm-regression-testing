"""Strict readers for the suite's saved schema (never create/repair caches)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

from rcm.experiments.artifacts import digest, file_hash, read_json
from rcm.experiments.cache import SCORING

STRATEGIES = ("replay_continuation", "full_data_continuation", "fresh_training")
SCORE_COLUMNS = ("rcm", "softmax_margin_risk", "incoming_similarity", "own_similarity")
REQUIRED = ("cve_id", "cwe_id", "true_label", "original_label", "old_prediction",
            "old_prediction_cwe", "updated_prediction", "updated_prediction_cwe",
            "old_correct", "eligible", "negative_flip", *SCORE_COLUMNS, "predicted_culprit_cwe")


@dataclass
class Run:
    directory: Path
    identity: dict
    manifest: dict
    metrics: dict
    frame: pd.DataFrame | None = None

    @property
    def config(self):
        return self.identity["config"]

    @property
    def strategy(self):
        return self.config["strategy"]

    @property
    def seed(self):
        return self.config["update_seed"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_path(root, relative):
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), f"Artifact path escapes root: {relative}")
    return path


def validate_manifest(m, incoming_count):
    old, new = m["old_cwes"], m["incoming_cwes"]
    mapping = m["cwe_to_active_id"]
    require(len(new) == incoming_count and len(set(old + new)) == len(old + new), "Invalid CWE sets")
    require(set(mapping) == set(old + new) and set(mapping.values()) == set(range(len(mapping))), "Invalid active CWE mapping")
    require(m["active_id_to_cwe"] == {str(v): k for k, v in mapping.items()}, "Invalid inverse CWE mapping")
    forward, backward = m["original_to_active"], m["active_to_original"]
    require(set(backward) == {str(v) for v in mapping.values()}, "Incomplete original label mapping")
    require(forward == {str(v): int(k) for k, v in backward.items()}, "Invalid original label mapping")
    require(all(backward[str(mapping[c])] == mapping[c] for c in old), "Old label mapping changed")
    ids = m["incoming_train_ids"]
    require(len(ids) == len(set(ids)) and bool(ids), "Duplicate/empty incoming training selection")


def discover_runs(root, seeds=(43, 44, 45), incoming_count=22, overrides=None, allow_integration=False, *,
                  on_discovery=None):
    """Discover by identity.json, never glob-first selection or filename hashes.

    Overrides map 'strategy:seed' to a run basename. Missing runs are returned in
    the discovery table; ambiguous/incompatible candidates require intervention.
    An optional callback receives the table before run validation.
    """
    root = Path(root).resolve()
    cfg = read_json(root / "resolved_config.json")
    status = read_json(root / "suite_status.json")
    require(allow_integration or not (cfg.get("smoke") or status.get("profile") == "smoke" or
            "smoke" in root.parts or cfg.get("integration_check_only")), "Smoke/integration artifacts rejected")
    overrides = overrides or {}
    expected = {(s, int(seed)) for s in STRATEGIES for seed in seeds}
    require(set(overrides) <= {f"{s}:{seed}" for s, seed in expected}, "Unknown run override")
    candidates = {key: [] for key in expected}
    for path in sorted((root / "runs").glob("*/identity.json")):
        identity = read_json(path)
        config = identity["config"]
        key = (config.get("strategy"), config.get("update_seed"))
        if key in expected and config.get("incoming_count") == incoming_count:
            require(identity.get("identity") == digest(dict(schema=identity.get("schema"), config=config)),
                    f"Invalid run identity: {path}")
            candidates[key].append((path.parent, identity))
    table, runs = [], []
    for strategy in STRATEGIES:
        for seed in seeds:
            choices = candidates[(strategy, seed)]
            override = overrides.get(f"{strategy}:{seed}")
            if override:
                choices = [c for c in choices if c[0].name == override]
                require(len(choices) == 1, f"Override does not identify one run: {override}")
            # Print all candidates before rejecting ambiguity.
            for directory, identity in choices:
                metrics_path = directory / "metrics.json"
                metrics = read_json(metrics_path) if metrics_path.exists() else {}
                complete = (directory / "complete.json").exists()
                table.append(dict(strategy=strategy, seed=seed, incoming_count=incoming_count,
                                  status="complete marker" if complete else "incomplete",
                                  score_identity=metrics.get("score_identity"), directory=str(directory)))
            if not choices:
                # Preserve exact expected basenames from suite_status even after
                # relocating an experiment root or losing a run identity file.
                prefix = f"c{incoming_count:02d}-{strategy}-seed{seed}-"
                saved_names = sorted({Path(p).name for p in status.get("run_directories", []) if Path(p).name.startswith(prefix)})
                for name in saved_names or [prefix + "<config-hash>"]:
                    table.append(dict(strategy=strategy, seed=seed, incoming_count=incoming_count,
                                      status="missing", score_identity=None,
                                      directory=str(root / "runs" / name)))
    discovery = pd.DataFrame(table)
    print("Discovered runs:\n" + discovery.to_string(index=False), flush=True)
    if on_discovery is not None:
        on_discovery(discovery)
    for strategy, seed in [(s, seed) for s in STRATEGIES for seed in seeds]:
        choices = candidates[(strategy, seed)]
        override = overrides.get(f"{strategy}:{seed}")
        if override:
            choices = [c for c in choices if c[0].name == override]
        require(len(choices) <= 1, f"Ambiguous runs for {strategy}:{seed}; set run_overrides explicitly")
        if not choices:
            continue
        directory, identity = choices[0]
        # Missing files are reported by the pipeline and do not erase other runs.
        paths = [directory / p for p in ("metrics.json", "active_manifest.json", "old_test_regressions.csv", "complete.json")]
        if not all(p.is_file() for p in paths):
            continue
        runs.append(load_run(directory, identity, incoming_count, allow_integration))
    return runs, discovery


def load_run(directory, identity, incoming_count, allow_integration=False):
    """Verify the consumed files against the suite completion marker."""
    metrics, manifest, marker = (read_json(directory / p) for p in
                                 ("metrics.json", "active_manifest.json", "complete.json"))
    require(allow_integration or not (identity["config"].get("integration_check_only") or
            metrics.get("integration_check_only")), f"Integration-check run rejected: {directory}")
    require(marker["identity"] == identity["identity"], f"Completion identity mismatch: {directory}")
    for name in ("metrics.json", "active_manifest.json", "old_test_regressions.csv"):
        require(marker.get("artifacts", {}).get(name) == file_hash(directory / name),
                f"Completion checksum mismatch: {directory / name}")
    validate_manifest(manifest, incoming_count)
    require(identity["config"]["context"]["active_mapping"] == manifest, "Manifest differs from run provenance")
    require(metrics["score_identity"] == identity["config"]["context"]["score_identity"], "Score provenance mismatch")
    return Run(directory, identity, manifest, metrics)


OUTCOME_COLUMNS = ("updated_prediction", "updated_prediction_cwe", "negative_flip")
FROZEN_COLUMNS = tuple(c for c in REQUIRED if c not in OUTCOME_COLUMNS)


FROZEN_INTEGERS = ("true_label", "original_label", "old_prediction", "old_correct", "eligible")
OUTCOME_INTEGERS = ("updated_prediction", "negative_flip")


def _example_csv(run, columns, integer_columns, *, include_extra=False):
    df = pd.read_csv(run.directory / "old_test_regressions.csv", dtype={"cve_id": str, "cwe_id": str},
                     usecols=None if include_extra else lambda name: name in columns)
    require(set(columns) <= set(df), f"Missing columns: {set(columns) - set(df)}")
    require(df.cve_id.notna().all() and df.cve_id.str.len().gt(0).all() and df.cve_id.is_unique,
            "Unique nonempty sample IDs required")
    for name in integer_columns:
        values = pd.to_numeric(df[name], errors="raise")
        require(np.isfinite(values).all() and np.equal(values, np.floor(values)).all(), f"Invalid integer {name}")
        df[name] = values.astype(int)
    return df.sort_values("cve_id").set_index("cve_id", drop=False)


def _validate_frozen_examples(run, df):
    require(np.isfinite(df[list(SCORE_COLUMNS)].to_numpy(dtype=float)).all(), "Nonfinite scores")
    mapping = run.manifest["cwe_to_active_id"]
    old, new = set(run.manifest["old_cwes"]), set(run.manifest["incoming_cwes"])
    for label, cwe in (("true_label", "cwe_id"), ("old_prediction", "old_prediction_cwe")):
        require(df[cwe].isin(mapping).all() and (df[cwe].map(mapping) == df[label]).all(), f"Invalid {cwe} mapping")
    require(df.cwe_id.isin(old).all() and df.old_prediction_cwe.isin(old).all(), "Old cohort contains incoming CWE")
    require(df.predicted_culprit_cwe.isin(new).all(), "Culprit outside incoming CWE set")
    original = df.true_label.astype(str).map(run.manifest["active_to_original"])
    require((df.original_label == original).all(), "Original labels differ from mapping")
    eligible = df.old_prediction == df.true_label
    require((df.eligible == eligible.astype(int)).all() and (df.old_correct == df.eligible).all(), "Eligibility inconsistent with V0 predictions")
    require(np.allclose(df.rcm, df.incoming_similarity - df.own_similarity, rtol=1e-7, atol=1e-7), "RCM formula mismatch")


def read_frozen_examples(run):
    frame = _example_csv(run, FROZEN_COLUMNS, FROZEN_INTEGERS)
    _validate_frozen_examples(run, frame)
    return frame.loc[:, list(FROZEN_COLUMNS)]


def read_examples(run, frozen=None):
    if frozen is None:
        df = _example_csv(run, REQUIRED, (*FROZEN_INTEGERS, *OUTCOME_INTEGERS), include_extra=True)
        _validate_frozen_examples(run, df)
    else:
        outcome = _example_csv(run, ("cve_id", *OUTCOME_COLUMNS), OUTCOME_INTEGERS)
        require(outcome.index.equals(frozen.index), "V1 CVE IDs differ from the verified frozen cohort")
        df = frozen.join(outcome.drop(columns="cve_id"))
    mapping = run.manifest["cwe_to_active_id"]
    old = set(run.manifest["old_cwes"])
    require(df.updated_prediction_cwe.isin(mapping).all() and
            (df.updated_prediction_cwe.map(mapping) == df.updated_prediction).all(),
            "Invalid updated_prediction_cwe mapping")
    eligible = df.eligible == 1
    flips = eligible & (df.updated_prediction != df.true_label)
    require((df.negative_flip == flips.astype(int)).all(), "Negative flip inconsistent with predictions")
    df["category"] = np.where(~flips, "still_correct", np.where(df.updated_prediction_cwe.isin(old), "old_to_old", "old_to_incoming"))
    df.loc[~eligible, "category"] = "ineligible"
    run.frame = df
    return run.frame

def validate_cohort(runs, v0):
    require(bool(runs), "No complete comparable saved runs")
    base = runs[0]
    fixed = ["cwe_id", "true_label", "original_label", "old_prediction", "old_prediction_cwe", "eligible", *SCORE_COLUMNS, "predicted_culprit_cwe"]
    for run in runs:
        read_examples(run)
        context = run.config["context"]
        require(context["v0"] == v0["identity"], "Run checkpoint differs from saved V0 identity")
        require({c: run.manifest["cwe_to_active_id"][c] for c in run.manifest["old_cwes"]} == v0["old_mapping"], "V0 CWE mapping differs")
        for key in ("v0", "data", "pretrained", "code", "dependencies", "scoring_max_length", "tokenizer_settings", "replay_ids", "score_identity"):
            require(key in context and context[key] == base.config["context"].get(key), f"Incompatible {key} provenance")
        require(run.manifest == base.manifest, "Incoming classes/training selection or active mapping differ")
        require(run.frame.index.equals(base.frame.index), "Different old-test sample IDs")
        # Exact saved scores must be frozen, not recomputed independently per run.
        require(run.frame[fixed].equals(base.frame[fixed]), "Incompatible cohort, V0 predictions, or frozen scores")
    print(f"Cohort/provenance checks passed: {len(base.frame)} old tests, {len(runs)} runs", flush=True)


def load_cache(root, identity, expected_kind):
    require(bool(re.fullmatch(r"[0-9a-f]{64}", identity)), f"Invalid cache identity: {identity}")
    directory = Path(root) / "cache" / identity
    print(f"Loading {expected_kind}: {directory}", flush=True)
    metadata = read_json(directory / "metadata.json")
    require(metadata["identity"] == identity == digest(metadata["key"]), f"Cache key identity mismatch: {directory}")
    require(metadata["key"]["kind"] == expected_kind, f"Unexpected cache kind: {directory}")
    require(file_hash(directory / "arrays.npz") == metadata["array_sha256"], f"Cache checksum mismatch: {directory}")
    with np.load(directory / "arrays.npz", allow_pickle=False) as saved:
        arrays = {k: saved[k] for k in saved.files}
    require("ids" in arrays and arrays["ids"].ndim == 1 and arrays["ids"].dtype.kind in "US" and
            all(str(c) for c in arrays["ids"]) and len(set(arrays["ids"].tolist())) == len(arrays["ids"]), "Invalid cache sample IDs")
    require(all(v.ndim >= 1 and len(v) == len(arrays["ids"]) for v in arrays.values()), "Cache arrays do not align")
    require(all(np.isfinite(v).all() for v in arrays.values() if np.issubdtype(v.dtype, np.number)), "Nonfinite cache values")
    return arrays, metadata


def aligned_cache(arrays, ids):
    index = {str(sample): i for i, sample in enumerate(arrays["ids"])}
    require(set(ids) <= set(index), "Sample IDs missing from cache")
    take = [index[sample] for sample in ids]
    return {k: v[take] for k, v in arrays.items()}


def resolve_embeddings(root, run, v0, *, reader=load_cache):
    scores, score_meta = reader(root, run.metrics["score_identity"], "subset_scores")
    key = score_meta["key"]
    require(key["scoring"] == SCORING, "Unsupported score-cache schema/geometry")
    require(key["mapping"] == run.manifest["cwe_to_active_id"] and key["incoming_train_ids"] == run.manifest["incoming_train_ids"], "Score cache selection differs")
    require(all(v.ndim == 1 for v in scores.values()), "Score cache arrays must be vectors")
    require(set(scores["ids"].tolist()) == set(run.frame.index), "Score cache cohort differs")
    scores = aligned_cache(scores, run.frame.index)
    for saved, column in (("labels", "true_label"), ("old_predictions", "old_prediction"),
                          *((c, c) for c in SCORE_COLUMNS)):
        require(saved in scores and np.allclose(scores[saved], run.frame[column], rtol=1e-7, atol=1e-7), f"Score cache/CSV mismatch: {saved}")
    for name in ("labels", "old_predictions", "predicted_culprit"):
        require(name in scores and np.issubdtype(scores[name].dtype, np.integer),
                f"Invalid integer score cache vector: {name}")
    inverse = run.manifest["active_id_to_cwe"]
    require([inverse[str(int(c))] for c in scores["predicted_culprit"]] == run.frame.predicted_culprit_cwe.tolist(), "Score culprit mismatch")
    frozen, metadata, dimensions = {}, {}, set()
    for name in ("old_train", "incoming_train", "old_test"):
        a, m = reader(root, key["frozen"][name], name)
        require(set(("embeddings", "predictions", "softmax", "ids", "labels")) <= set(a), f"Missing frozen arrays: {name}")
        require(a["embeddings"].ndim == 2 and np.all(np.linalg.norm(a["embeddings"], axis=1) > 0), f"Invalid embeddings: {name}")
        require(all(a[c].ndim == 1 for c in ("predictions", "softmax", "labels")), "Invalid frozen vector shapes")
        require(all(np.issubdtype(a[c].dtype, np.integer) for c in ("predictions", "labels")), "Invalid frozen integer labels/predictions")
        require(set(a["predictions"].tolist()) <= set(v0["old_mapping"].values()), "Frozen predictions outside old CWE mapping")
        context = m["key"]["context"]
        require(context["checkpoint"] == v0["identity"] and context["scoring"] == SCORING, "Frozen checkpoint/scoring mismatch")
        require(context["max_length"] == run.config["context"]["scoring_max_length"] and context["tokenizer_settings"] == run.config["context"]["tokenizer_settings"], "Frozen tokenizer settings mismatch")
        require(context.get("tokenizer") and (not metadata or context == metadata["old_train"]["key"]["context"]), "Frozen contexts differ")
        rows = m["key"]["rows"]
        require([r["cve_id"] for r in rows] == a["ids"].tolist() and [r["label"] for r in rows] == a["labels"].tolist(), "Frozen rows/labels mismatch")
        original_cwes = {run.manifest["active_to_original"][str(label)]: cwe for cwe, label in run.manifest["cwe_to_active_id"].items()}
        for row in rows:
            if row["label"] in original_cwes:
                require(row["cwe_id"] == original_cwes[row["label"]], "Frozen original CWE mapping mismatch")
        dimensions.add(a["embeddings"].shape[1])
        frozen[name], metadata[name] = a, m
    require(len(dimensions) == 1, "Frozen embedding dimensions differ")
    train_ids = set(frozen["old_train"]["ids"]) | set(frozen["incoming_train"]["ids"])
    require(not set(frozen["old_train"]["ids"]) & set(frozen["incoming_train"]["ids"]), "Training phases overlap")
    require(not train_ids & set(frozen["old_test"]["ids"]), "Train/test overlap")
    test = aligned_cache(frozen["old_test"], run.frame.index)
    require(set(test["ids"]) == set(frozen["old_test"]["ids"]), "Frozen test cohort differs")
    for name, column in (("labels", "true_label"), ("predictions", "old_prediction"), ("softmax", "softmax_margin_risk")):
        require(np.allclose(test[name], run.frame[column], rtol=1e-7, atol=1e-7), f"Frozen test mismatch: {name}")
    frozen["old_test"] = test
    # incoming cached labels are ORIGINAL labels, not active classifier labels.
    incoming = aligned_cache(frozen["incoming_train"], run.manifest["incoming_train_ids"])
    backward = run.manifest["active_to_original"]
    allowed = {backward[str(run.manifest["cwe_to_active_id"][c])] for c in run.manifest["incoming_cwes"]}
    require(set(incoming["labels"].tolist()) == allowed, "Selected incoming original labels differ")
    frozen["selected_incoming"] = incoming
    require(set(frozen["old_train"]["labels"].tolist()) == set(v0["old_mapping"].values()), "Old training classes differ")
    return frozen, dict(score=score_meta, frozen=metadata)
