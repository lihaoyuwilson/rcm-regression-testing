"""Sequential orchestration; reusable data/training/scoring logic lives separately."""
from __future__ import annotations

import importlib.metadata
import json
import gc
import platform
import shutil
import subprocess
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rcm.data import prepare_cve_splits
from rcm.nvd import convert_feeds, download_years
from rcm.workflows.score_preupdate import extract
from .artifacts import (claim, digest, file_hash, is_complete, mark_complete,
                        read_json, tree_identity, write_csv, write_json)
from .cache import frozen_artifacts, subset_scores
from .config import plan_conditions, resolve_config, training_settings
from .data import active_subset, fixed_replay, load_prepared
from .metrics import evaluate_run
from .reporting import aggregate
from .training import select_device, train_model


def provenance():
    repository = Path(__file__).resolve().parents[2]
    def git(*args):
        result = subprocess.run(["git", "-C", str(repository), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    versions = {}
    for name in ("torch", "numpy", "transformers", "accelerate", "scipy", "matplotlib", "tokenizers", "safetensors"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    sources = {str(p.relative_to(repository)): file_hash(p)
               for folder in ("rcm", "scripts") for p in sorted((repository / folder).rglob("*.py"))}
    return dict(repository_commit=git("rev-parse", "HEAD"), repository_dirty=bool(git("status", "--porcelain")),
                code_sha256=digest(sources), source_files=sources, dependencies=versions,
                python=platform.python_version())


def prepare_data(cfg, root):
    if cfg["prepared_data_dir"]:
        directory = Path(cfg["prepared_data_dir"]).resolve()
        print(f"Use prepared data: {directory}", flush=True)
        return directory
    directory = root / "prepared_data"
    preparation_config = {k: cfg[k] for k in ("data_split_seed", "old_count", "pool_count", "source_csv", "years")}
    preparation_path = root / "preparation.json"
    if (directory / "manifest.json").exists():
        saved = read_json(preparation_path)
        if saved["config"] != preparation_config:
            raise ValueError("Existing dataset preparation configuration differs; use another output directory")
        if saved["source"] and file_hash(saved["source"]) != saved["source_sha256"]:
            raise ValueError("Original dataset source has changed")
        print(f"Reuse fixed preparation: {directory}", flush=True)
        return directory
    source = Path(cfg["source_csv"]).resolve() if cfg["source_csv"] else root / "source" / "cve.csv"
    feeds = {}
    if not cfg["source_csv"]:
        paths = download_years(cfg["years"], root / "source" / "nvd_feeds")
        report = convert_feeds(paths, source)
        feeds = {str(p): file_hash(p) for p in paths}
        write_json(root / "source" / "nvd_source.json", dict(report=report, feed_sha256=feeds,
                    downloaded_at_utc=datetime.now(timezone.utc).isoformat()))
    print(f"Prepare fixed splits once from {source}", flush=True)
    prepare_cve_splits(source, directory, old_count=cfg["old_count"], new_count=cfg["pool_count"],
                       seed=cfg["data_split_seed"])
    write_json(preparation_path, dict(config=preparation_config, source=str(source), source_sha256=file_hash(source), feeds=feeds))
    return directory


def _run_suite(raw_config, *, profile="all", resume=False, plan_only=False):
    cfg = resolve_config(raw_config)
    root = Path(cfg["output_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if cfg["smoke"] or profile == "smoke":
        if not cfg["smoke"]:
            raise ValueError("The smoke profile requires smoke=true (use configs/experiment_smoke.json)")
        import torch
        torch.set_num_threads(1)
        from .smoke import create_fixture
        source, pretrained = create_fixture(root / "fixture")
        cfg["source_csv"] = str(source)
        cfg["pretrained_model"] = str(pretrained)
        print("INTEGRATION CHECK ONLY: synthetic fixture and tiny BERT", flush=True)
    conditions = plan_conditions(cfg, profile)
    if not conditions:
        raise ValueError("Restrictions produced no conditions")
    print(json.dumps(dict(profile=profile, planned_v1_runs=len(conditions), conditions=conditions,
                          class_sweep_reference="22-class replay is reused; standalone sweep computes a missing reference"), indent=2), flush=True)
    if plan_only:
        return {"conditions": conditions, "planned_v1_runs": len(conditions)}
    env = provenance()
    invocation_id = digest(dict(config=cfg, profile=profile, provenance=env))
    write_json(root / "invocations" / f"{invocation_id}.json", dict(config=cfg, profile=profile, provenance=env, conditions=conditions))
    write_json(root / "resolved_config.json", cfg)
    write_json(root / "provenance.json", env)
    data_dir = prepare_data(cfg, root)
    manifest, splits, fingerprints = load_prepared(data_dir)
    if manifest["old_class_count"] != cfg["old_count"] or manifest["incoming_class_count"] != cfg["pool_count"]:
        raise ValueError("Configured old/pool counts differ from prepared manifest")
    if manifest["seed"] != cfg["data_split_seed"]:
        raise ValueError("data_split_seed must match supplied prepared manifest")
    # Immutable snapshot: each preparation gets its own content-addressed directory.
    snapshot = root / "data_manifests" / digest(fingerprints)
    snapshot.mkdir(parents=True, exist_ok=True)
    for filename in fingerprints:
        target = snapshot / filename
        if not target.exists():
            shutil.copy2(data_dir / filename, target)
        elif file_hash(target) != fingerprints[filename]:
            raise ValueError("Damaged saved split snapshot")
    write_json(snapshot / "fingerprints.json", fingerprints)
    original_source = Path(cfg["source_csv"] or manifest.get("source_file", ""))
    source_info = dict(source_reference=str(original_source),
                       source_sha256=file_hash(original_source) if original_source.is_file() else None,
                       note="Source file unavailable; fixed prepared split fingerprints identify the actual experiment data"
                            if not original_source.is_file() else "Source file fingerprint recorded")
    write_json(snapshot / "source_identity.json", source_info)
    print(f"Fixed data: old classes {len(manifest['old_cwes'])}; incoming pool {len(manifest['incoming_cwes'])}; "
          f"counts { {s: {p: len(v) for p,v in rows.items()} for s,rows in splits.items()} }", flush=True)
    replay = fixed_replay(splits["train"]["old"], root / "replay.json",
                          fraction=cfg["replay_fraction"], seed=cfg["replay_seed"])
    # Validate every subset/budget before training V0 or spending GPU time.
    subsets = {}
    for count in sorted({c["incoming_count"] for c in conditions}):
        subsets[count] = active_subset(manifest, splits, count, subset_seed=cfg["subset_seed"],
                                       train_budget=cfg["incoming_train_budget"], sample_seed=cfg["incoming_sample_seed"])
    old_count = cfg["old_count"]
    old_mapping = {c: int(manifest["label_to_id"][c]) for c in manifest["old_cwes"]}
    # Snapshot the original pretrained source (including tokenizer) once. This
    # fixes the source for all fresh conditions even if the remote branch moves.
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = select_device(cfg["device"])
    source = cfg["pretrained_model"]
    if Path(source).is_dir():
        pretrained = Path(source).resolve()
    else:
        pretrained = root / "pretrained_source"
        source_request = dict(model=source, tokenizer_settings=cfg["tokenizer_settings"])
        source_identity = claim(pretrained, source_request, resume)
        if (pretrained / "complete.json").exists() and not is_complete(pretrained, source_identity):
            raise ValueError("Pinned original pretrained source is corrupt; restore it or use another output directory")
        if not is_complete(pretrained, source_identity):
            from huggingface_hub import snapshot_download
            # Copy original files, without generating a temporary task model/head.
            downloaded = Path(snapshot_download(repo_id=source, allow_patterns=[
                "config.json", "*.safetensors", "*.bin", "*.index.json",
                "tokenizer*", "vocab*", "merges.txt", "special_tokens_map.json",
                "added_tokens.json", "*.model", "*.txt"]))
            shutil.copytree(downloaded, pretrained / "model", dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns(".cache", ".locks"))
            write_json(pretrained / "source_revision.json", dict(model=source, snapshot_revision=downloaded.name))
            mark_complete(pretrained, source_identity, ["model", "source_revision.json"])
        pretrained = pretrained / "model"
    pretrained_identity = tree_identity(pretrained)
    base_context = dict(data=fingerprints, pretrained=pretrained_identity,
                        code=env["code_sha256"], dependencies=env["dependencies"])
    if cfg["v0_checkpoint"]:
        v0 = Path(cfg["v0_checkpoint"]).resolve()
        print(f"Use supplied V0: {v0}", flush=True)
    else:
        v0, _ = train_model(root / "v0", strategy="v0", v0_path=None,
                            pretrained_path=pretrained, tokenizer_path=pretrained,
                            label_to_id=old_mapping, old_count=old_count,
                            train_rows=splits["train"]["old"], val_rows=splits["val"]["old"],
                            settings=training_settings(cfg, "v0"), seed=cfg["v0_seed"],
                            identity_context=base_context, resume=resume, device=device,
                            tokenizer_settings=cfg["tokenizer_settings"])
    v0_identity = tree_identity(v0)
    write_json(root / "resolved_paths.json", dict(output_dir=str(root), prepared_data_dir=str(data_dir),
               split_snapshot=str(snapshot), original_pretrained_dir=str(pretrained),
               v0_checkpoint=str(v0), device=device, actual_data_split_seed=manifest["seed"]))
    write_json(root / "v0_identity.json", dict(checkpoint=str(v0), identity=v0_identity,
                                              old_mapping=old_mapping, v0_training_seed=cfg["v0_seed"],
                                              externally_supplied=bool(cfg["v0_checkpoint"])))
    tokenizer = AutoTokenizer.from_pretrained(v0, **cfg["tokenizer_settings"])
    original_tokenizer = AutoTokenizer.from_pretrained(pretrained, **cfg["tokenizer_settings"])
    if tokenizer.get_vocab() != original_tokenizer.get_vocab():
        raise ValueError("V0 and original pretrained tokenizers have different vocabularies")
    del original_tokenizer
    frozen_model = AutoModelForSequenceClassification.from_pretrained(v0).to(device)
    if frozen_model.config.num_labels != old_count or frozen_model.config.label2id != old_mapping:
        raise ValueError("V0 outputs/CWE mapping do not match prepared old classes")
    print("Compute/cache pre-update artifacts through frozen V0", flush=True)
    frozen, frozen_keys = frozen_artifacts(root / "cache", frozen_model, tokenizer, splits,
                                          checkpoint_identity=v0_identity, device=device,
                                          batch_size=cfg["scoring_batch_size"], max_length=cfg["scoring_max_length"],
                                          tokenizer_settings=cfg["tokenizer_settings"])
    del frozen_model, tokenizer
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    scored = {}
    for count, (subset, metadata) in subsets.items():
        scored[count] = subset_scores(root / "cache", frozen, frozen_keys, subset, metadata, old_count)
    results, failures, planned_paths = [], [], []
    for index, condition in enumerate(conditions, 1):
        count, strategy, seed = condition["incoming_count"], condition["strategy"], condition["update_seed"]
        subset, metadata = subsets[count]
        scores, score_identity = scored[count]
        training_old = replay if strategy == "replay_continuation" else subset["train"]["old"]
        train_rows = training_old + subset["train"]["new"]
        val_rows = subset["val"]["old"] + subset["val"]["new"]
        settings = training_settings(cfg, strategy)
        context = dict(base_context, v0=v0_identity, active_mapping=metadata,
                       replay_ids=[r["cve_id"] for r in replay], score_identity=score_identity,
                       scoring_max_length=cfg["scoring_max_length"], tokenizer_settings=cfg["tokenizer_settings"])
        run_config = dict(incoming_count=count, strategy=strategy, update_seed=seed,
                          context=context, training=settings, budgets=cfg["budgets"],
                          bootstrap_seed=cfg["bootstrap_seed"], bootstrap_repetitions=cfg["bootstrap_repetitions"],
                          device=device, integration_check_only=cfg["smoke"])
        run_name = f"c{count:02d}-{strategy}-seed{seed}-{digest(run_config)[:12]}"
        directory = root / "runs" / run_name
        planned_paths.append(str(directory))
        print(f"Condition {index}/{len(conditions)}: {run_name}", flush=True)
        model = tok = None
        try:
            identity = claim(directory, run_config, resume)
            if is_complete(directory, identity):
                print("Valid completion marker: skip condition", flush=True)
                results.append((condition, read_json(directory / "metrics.json"),
                                read_json(directory / "training" / "training_summary.json")))
                continue
            write_json(directory / "active_manifest.json", metadata)
            write_json(directory / "data_counts.json", dict(
                old_training_count=len(training_old), incoming_training_count=len(subset["train"]["new"]),
                full_old_training_count=len(splits["train"]["old"]), replay_count=len(replay),
                incoming_to_replay_ratio=len(subset["train"]["new"]) / len(replay),
                incoming_to_old_training_ratio=len(subset["train"]["new"]) / len(training_old),
                replay_ids=[r["cve_id"] for r in replay], class_frequencies=metadata["class_frequencies"],
                actual_training_class_frequencies=dict(Counter(r["cwe_id"] for r in train_rows))))
            checkpoint, history = train_model(directory / "training", strategy=strategy,
                    v0_path=v0, pretrained_path=pretrained, tokenizer_path=pretrained,
                    label_to_id=metadata["cwe_to_active_id"], old_count=old_count,
                    train_rows=train_rows, val_rows=val_rows, settings=settings, seed=seed,
                    identity_context=context, resume=resume, device=device,
                    tokenizer_settings=cfg["tokenizer_settings"])
            print(f"Evaluate selected V1: {checkpoint}", flush=True)
            model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device)
            tok = AutoTokenizer.from_pretrained(checkpoint, **cfg["tokenizer_settings"])
            _, old_pred, _ = extract(model, tok, subset["test"]["old"], device,
                                    cfg["scoring_batch_size"], settings["max_length"])
            _, new_pred, _ = extract(model, tok, subset["test"]["new"], device,
                                    cfg["scoring_batch_size"], settings["max_length"])
            del model, tok
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            metrics, examples, curve = evaluate_run(subset["test"]["old"], subset["test"]["new"],
                            old_pred, new_pred, scores, metadata["cwe_to_active_id"], budgets=cfg["budgets"],
                            bootstrap_repetitions=cfg["bootstrap_repetitions"], bootstrap_seed=cfg["bootstrap_seed"])
            metrics["score_identity"] = score_identity
            metrics["integration_check_only"] = cfg["smoke"]
            write_json(directory / "metrics.json", metrics)
            write_csv(directory / "old_test_regressions.csv", examples)
            write_csv(directory / "incoming_test_predictions.csv", [dict(cve_id=r["cve_id"], cwe_id=r["cwe_id"],
                       true_label=r["label"], original_label=r["original_label"], updated_prediction=int(p),
                       updated_prediction_cwe=metadata["active_id_to_cwe"][str(p)]) for r, p in zip(subset["test"]["new"], new_pred)])
            write_csv(directory / "recall_curve.csv", curve)
            write_csv(directory / "budget_metrics.csv", metrics["ranking"]["comparisons"])
            write_csv(directory / "per_cwe.csv", metrics["per_cwe"])
            (directory / "failure.json").unlink(missing_ok=True)
            mark_complete(directory, identity, ["metrics.json", "old_test_regressions.csv", "incoming_test_predictions.csv",
                         "recall_curve.csv", "budget_metrics.csv", "per_cwe.csv", "active_manifest.json", "data_counts.json",
                         "training/best_model", "training/training_summary.json", "training/history.json", "training/complete.json"])
            results.append((condition, metrics, history))
            print(f"Metrics: flips={metrics['behavior']['negative_flips']}; "
                  f"Recall@5 RCM={metrics['ranking']['rcm']['recall_at_5pct']}, "
                  f"Softmax={metrics['ranking']['softmax']['recall_at_5pct']}; saved {directory}", flush=True)
        except Exception as exc:
            failure = dict(condition=condition, error=str(exc), traceback=traceback.format_exc())
            write_json(directory / "failure.json", failure)
            failures.append(failure)
            print(f"FAILED {run_name}: {exc}", flush=True)
        finally:
            model = tok = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    aggregate(results, root / "summary", smoke=cfg["smoke"])
    status = dict(profile=profile, planned=len(conditions), completed=len(results), failures=failures,
                  run_directories=planned_paths, invocation_id=invocation_id, complete=not failures and len(results) == len(conditions))
    write_json(root / "suite_status.json", status)
    print(f"Saved tables and plots: {root / 'summary'}; {len(results)}/{len(conditions)} complete", flush=True)
    if not status["complete"]:
        raise RuntimeError(f"Experiment suite incomplete: {len(failures)} failed conditions; see {root / 'suite_status.json'}")
    (root / "suite_failure.json").unlink(missing_ok=True)
    return status


def run_suite(raw_config, *, profile="all", resume=False, plan_only=False):
    try:
        return _run_suite(raw_config, profile=profile, resume=resume, plan_only=plan_only)
    except Exception as exc:
        if not plan_only:
            root = Path(raw_config.get("output_dir", "outputs/experiment_suite")).resolve()
            write_json(root / "suite_failure.json", dict(complete=False, profile=profile,
                       error=str(exc), traceback=traceback.format_exc()))
        raise
