"""Run the final ranking experiment on saved artifacts on CPU."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import os
import platform
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from rcm.experiments.artifacts import digest, file_hash, write_json

from .artifacts import load_cache, read_examples, require, resolve_embeddings
from .final_ranking_inputs import (COUNTS, MATRIX, SEEDS, InputError, Inventory, discover, inspect_caches,
                                   load_runs, plan_conditions, read_snapshot, validate_matched_runs,
                                   validate_training_inputs)
from .final_ranking_metrics import (CHALLENGER, FINAL_PAIRS, PRIMARY, PRIMARY_BUDGET, dominance_tables,
                                    evaluate_condition, expanded_cwe_concentration, old_margin_agreement, summaries)
from .ranking_variants import METHODS, build_frozen_scores, make_rankings
from .variant_evaluation import budget_size
from .variant_pipeline import DEFAULT_BUDGETS, SCORING_SETTINGS, cache_paths, check_run_outcomes, source_code

DEFAULT_ROOT = "/content/drive/MyDrive/rcm-experiments/rcm-all-bf16-b32-v1"
OUTPUT_NAME = "final_ranking_robustness"
COMPRESSED = {"frozen_scores", "rankings", "fusion_trace", "discovery_curves", "random_reference", "selection_changes",
              "per_cwe", "per_cwe_comparisons", "per_cwe_seed_summary", "per_cwe_paired_seed_summary"}


@dataclass
class FinalRankingConfig:
    experiment_root: str = DEFAULT_ROOT
    output_dir: str | None = None
    update_seeds: tuple[int, ...] = SEEDS
    condition_matrix: dict = field(default_factory=lambda: MATRIX.copy())
    report_budgets_pct: tuple[int, ...] = DEFAULT_BUDGETS
    run_overrides: dict[str, str] = field(default_factory=dict)
    allow_synthetic_fixture: bool = False


@dataclass
class FrozenRanking:
    scores: pd.DataFrame
    orders: dict
    test_scores: pd.DataFrame
    selected_ids: dict
    incoming_centroids: dict


def validate_nested_pair(lower, upper, left, right):
    """Assert geometry only when the actual shared centroid inputs justify it."""
    require(left.selected_ids.keys() < right.selected_ids.keys(), f"Incoming manifests are not nested: c{lower} -> c{upper}")
    same_rows = all(ids == right.selected_ids[cwe] for cwe, ids in left.selected_ids.items())
    require(left.test_scores.index.equals(right.test_scores.index), f"Old test cohorts differ: c{lower} -> c{upper}")
    for method in ("softmax", "old_margin"):
        require(left.test_scores[method].equals(right.test_scores[method]) and
                np.array_equal(left.orders[method], right.orders[method]),
                f"{method} scores/rankings differ: c{lower} -> c{upper}")
    row = dict(lower_count=lower, upper_count=upper, shared_classes=len(left.selected_ids), nested_classes=True,
               identical_shared_training_rows=same_rows, softmax_invariant=True, old_margin_invariant=True)
    for field_name in ("A", "rcm3"):
        row[f"{field_name}_nondecreasing"] = None
        row[f"{field_name}_minimum_change"] = None
    if same_rows:
        for cwe, centroid in left.incoming_centroids.items():
            require(np.allclose(centroid, right.incoming_centroids[cwe], atol=2e-6, rtol=2e-6),
                    f"Shared rows produced different {cwe} centroid: c{lower} -> c{upper}")
        for name in ("A", "rcm3"):
            low, high = left.test_scores[name].to_numpy(), right.test_scores[name].to_numpy()
            require(np.all((high >= low) | np.isclose(high, low, rtol=2e-6, atol=2e-6)),
                    f"{name} decreased with shared training rows: c{lower} -> c{upper}")
            row[f"{name}_nondecreasing"] = True
            row[f"{name}_minimum_change"] = float((high - low).min()) if len(low) else None
    return row


def freeze_rankings(root, bases, v0, prepared, splits, budgets, sources, status):
    rankings, tables, vectors = {}, {}, {}
    shared_old = {}
    source_caches = sources["caches_by_count"] = {}

    def read_cache(root, identity, kind):
        try:
            return load_cache(root, identity, kind)
        except (OSError, ValueError, KeyError, TypeError, BadZipFile, EOFError) as exc:
            paths = cache_paths(root, identity)
            raise InputError("unavailable" if isinstance(exc, FileNotFoundError) else "incompatible",
                             f"{paths[0]} / {paths[1]}: {exc}") from exc

    load_frozen = lru_cache(maxsize=4)(read_cache)

    def read_cache_with_reuse(root, identity, kind):
        reader = read_cache if kind == "subset_scores" else load_frozen
        return reader(root, identity, kind)

    for count, run in bases.items():
        try:
            print(f"c{count}: validating frozen inputs and reproducing saved A, B, RCM and culprits", flush=True)
            frozen, metadata = resolve_embeddings(root, run, v0, reader=read_cache_with_reuse)
            meta = metadata["frozen"]
            selected = validate_training_inputs(run, prepared, splits, meta, root)
            for kind in ("old_train", "old_test"):
                identity = meta[kind]["identity"], meta[kind]["array_sha256"]
                require(shared_old.setdefault(kind, identity) == identity,
                        f"Incompatible frozen {kind} identity: {cache_paths(root, identity[0])[0]}")
            require(meta["old_train"]["key"]["context"] == meta["incoming_train"]["key"]["context"],
                    "Incompatible incoming tokenizer/embedding provenance")
            source_caches[count] = {}
            for kind, entry in {"subset_scores": metadata["score"], **meta}.items():
                path, arrays = cache_paths(root, entry["identity"])
                source_caches[count][kind] = dict(
                    identity=entry["identity"], metadata_path=str(path.relative_to(root)), metadata_sha256=file_hash(path),
                    arrays_path=str(arrays.relative_to(root)), arrays_sha256=entry["array_sha256"])
            sources["v0"] = {**meta["old_train"]["key"]["context"], "old_mapping": v0["old_mapping"]}
            sources.setdefault("incoming_selection_sha256", {})[count] = digest(run.manifest["incoming_train_ids"])
            all_scores, classes, raw, unit, error = build_frozen_scores(frozen, run.manifest, run.frame, eligible_only=False)
            status.setdefault("max_score_reproduction_error", {})[count] = error
            scores = all_scores.loc[all_scores.eligible == 1].copy()
            orders, ranks, traces = make_rankings(scores)
            incoming = {row.cwe_id: unit[row.vector_row] for row in classes.itertuples() if row.group == "incoming"}
            rankings[count] = FrozenRanking(scores, orders, all_scores[["A", "rcm3", "softmax", "old_margin"]], selected, incoming)
            for table_name, table in (("frozen_scores", scores), ("rankings", ranks), ("fusion_trace", traces),
                                      ("centroid_classes", classes), ("old_margin_agreement", old_margin_agreement(scores, orders, budgets))):
                tables.setdefault(table_name, []).append(table.assign(incoming_count=count))
            vectors.update({f"c{count}_raw": raw, f"c{count}_unit": unit})
            print(f"c{count}: froze {len(orders)} complete orders over {len(scores):,} eligible tests", flush=True)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            paths = [run.directory / name for name in ("active_manifest.json", "old_test_regressions.csv")]
            path, _ = cache_paths(root, run.metrics["score_identity"])
            raise InputError(getattr(exc, "kind", "incompatible"), f"c{count} ({path}; {', '.join(map(str, paths))}): {exc}") from exc
    tables["nesting_checks"] = [pd.DataFrame([
        validate_nested_pair(a, b, rankings[a], rankings[b]) for a, b in zip(COUNTS, COUNTS[1:])
    ])]
    return rankings, tables, vectors


def evaluate_saved_runs(runs, frozen, tables, budgets):
    validated = []
    for condition, run in runs.items():
        print(f"Evaluating saved V1 outcomes for {condition.key}", flush=True)
        try:
            read_examples(run, frozen=run.frame)
            observed = check_run_outcomes(run)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            raise InputError("incompatible", f"{condition.key} ({run.directory / 'old_test_regressions.csv'}): {exc}") from exc
        validated.append(dict(incoming_count=condition.incoming_count, strategy=condition.strategy, seed=condition.seed,
                              status="validated", **observed))
        ranking = frozen[condition.incoming_count]
        for name, result in evaluate_condition(condition, run, ranking.scores, ranking.orders, budgets).items():
            tables.setdefault(name, []).append(result)
    tables["validated_runs"] = [pd.DataFrame(validated)]
    for name in list(tables):
        tables[name] = pd.concat(tables[name], ignore_index=True)
    tables["dominance_comparisons"] = dominance_tables(tables)
    tables["expanded_cwe_concentration"] = expanded_cwe_concentration(tables["per_cwe_comparisons"])
    tables.update(summaries(tables))
    return tables


def save_results(output, config, tables, vectors):
    from .final_ranking_report import write_report

    with TemporaryDirectory(prefix=".staging-", dir=output) as temporary:
        stage = Path(temporary)
        print("Saving result tables and ranking handoff", flush=True)
        for name, table in tables.items():
            compressed = name in COMPRESSED
            table.to_csv(stage / (f"{name}.csv.gz" if compressed else f"{name}.csv"), index=False,
                         na_rep="", compression={"method": "gzip", "compresslevel": 5} if compressed else None)
        np.savez_compressed(stage / "centroids.npz", **vectors)
        write_report(stage, tables, config)
        print("Rendering CPU figures and offline interactive HTML", flush=True)
        cache_env = {"MPLCONFIGDIR": str(stage / ".matplotlib"), "XDG_CACHE_HOME": str(stage / ".cache")}
        previous = {name: os.environ.get(name) for name in cache_env}
        os.environ.update(cache_env)
        try:
            from .final_ranking_plots import save_figures

            save_figures(tables, stage, config.allow_synthetic_fixture)
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        names = sorted(path.name for path in stage.iterdir() if path.is_file())
        for name in names:
            (stage / name).replace(output / name)
    return names


def analyze(config: FinalRankingConfig):
    root = Path(config.experiment_root).expanduser().resolve()
    if not root.is_dir():
        raise InputError("unavailable", f"Experiment root missing: {root}")
    parent = root / "diagnostics" / OUTPUT_NAME
    requested = Path(config.output_dir).expanduser() if config.output_dir else parent
    require(requested.resolve() == parent and parent.resolve() == parent, f"Expected a safe output path at {parent}")
    parent.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("attempt-%Y%m%dT%H%M%SZ-")
    output = Path(mkdtemp(prefix=prefix, dir=parent))
    print(f"Diagnostics directory: {output}", flush=True)
    status = dict(status="running", output_dir=str(output), checks=[])
    inventory, sources = Inventory(root), {}
    write_json(output / "validation.json", status)
    stage = "validation"
    try:
        plan = plan_conditions(config.condition_matrix, config.update_seeds)
        budgets = list(config.report_budgets_pct)
        require(tuple(budgets) == DEFAULT_BUDGETS and all(type(pct) is int for pct in budgets),
                f"Use the predefined named budgets: {DEFAULT_BUDGETS}")
        write_json(output / "analysis_config.json", {
            **asdict(config), "experiment_root": str(root), "output_dir": str(output),
            "conditions": [asdict(condition) for condition in plan], "methods": METHODS, "primary_method": PRIMARY,
            "challenger": CHALLENGER, "primary_budget_pct": PRIMARY_BUDGET, "paired_comparisons": FINAL_PAIRS,
            "scoring_settings": SCORING_SETTINGS,
        })
        repo = Path(__file__).resolve().parents[2]
        info = source_code()
        info['platform'] = platform.platform()
        for path in [*Path(__file__).parent.glob("final_ranking*.py"),
                     repo / "scripts/final_ranking_robustness.py", repo / "notebooks/final_ranking_robustness_colab.ipynb",
                     repo / "rcm/experiments/data.py", repo / "rcm/experiments/artifacts.py", repo / "rcm/update_data.py"]:
            info["files"][str(path.relative_to(repo))] = file_hash(path)
        sources["analysis_code"] = info
        print(f"Analysis source commit: {info['commit']}; Python {info['python']}; {info['platform']}; {info['packages']}", flush=True)
        suite, selected = discover(root, plan, config.run_overrides, inventory, output)
        runs, v0 = load_runs(root, suite, selected, config.allow_synthetic_fixture, inventory, sources)
        bases, context = validate_matched_runs(runs, v0)
        status["checks"].append("Run identities, completion SHA-256, CVE IDs and common frozen provenance")
        inspect_caches(root, bases, inventory, output)
        prepared, splits = read_snapshot(root, context, v0, inventory, sources)
        rankings, tables, vectors = freeze_rankings(root, bases, v0, prepared, splits, budgets, sources, status)
        status["checks"].append("Split membership, tokenizer/cache identity, training-only centroids, score reproduction and nesting")
        del splits
        print("All four sets of rankings are frozen. Joining V1 outcomes by CVE ID.", flush=True)
        results = evaluate_saved_runs(runs, rankings, tables, budgets)
        status["checks"].append("V1 mappings and flip counts, equal prefix sizes, full-budget totals and paired gain/loss identities")
        stage = "output"
        status["generated_files"] = save_results(output, config, results, vectors)
        n = len(rankings[22].scores)
        status.update(status="complete", runs=len(runs), incoming_counts=COUNTS, eligible_tests=n,
                      method_run_evaluations=len(METHODS) * len(runs), primary_tests_selected=budget_size(n, PRIMARY_BUDGET),
                      synthetic_fixture=config.allow_synthetic_fixture)
    except Exception as exc:
        kind = getattr(exc, "kind", "unavailable" if isinstance(exc, FileNotFoundError) else
                       "incompatible" if stage == "validation" else "output_error")
        status.update(status="incomplete", error_kind=kind, error=str(exc))
        (output / "findings.md").write_text(f"# Analysis incomplete\n\n{exc}\n", encoding="utf-8")
        raise
    finally:
        write_json(output / "artifact_availability.json", inventory.files)
        write_json(output / "source_artifacts.json", sources)
        write_json(output / "validation.json", status)
    print(f"Complete: {status['method_run_evaluations']} ranking evaluations over {status['runs']} saved V1 runs", flush=True)
    return status
