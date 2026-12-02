"""Run the c22 comparison from saved CSV, JSON, and NPZ artifacts only."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from pathlib import Path
import fcntl
import os
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from rcm.experiments.artifacts import digest, file_hash, read_json, write_json
from rcm.experiments.cache import SCORING

from .artifacts import STRATEGIES, checked_path, discover_runs, require, resolve_embeddings, validate_cohort
from .ranking_variants import METHODS, build_frozen_scores, make_rankings
from .variant_evaluation import COUNT_FIELDS, RECALL_FIELDS, budget_size, evaluate_run, seed_summary
from .variant_report import build_report

OUTPUT_NAME = "rcm_variants_c22"
DEFAULT_BUDGETS = (1, 2, 5, 10, 15, 20, 30, 50, 100)
ROOT_FILES = ("resolved_config.json", "resolved_paths.json", "v0_identity.json", "suite_status.json")
RUN_FILES = ("identity.json", "active_manifest.json", "old_test_regressions.csv", "metrics.json", "complete.json")
FLOAT_METRICS = (*RECALL_FIELDS, "selection_precision")
PAIR_METRICS = ("recall_difference_pp", "additional_regressions", "gained", "lost",
                "old_to_old_recall_difference_pp", "old_to_incoming_recall_difference_pp",
                "additional_old_to_old", "additional_old_to_incoming", "new_nonregressing",
                "overlap", "selected_set_jaccard")
CURVE_METRICS = ("discovery_auc", "tests_for_80pct_recall", "budget_pct_for_80pct_recall")
SCORING_SETTINGS = dict(
    schema=1, frozen=SCORING, centroid_rule="Mean original training vectors, then L2 normalize",
    centroid_ties="First maximum in ascending active label order",
    dominance_ties="Exact equality of computed A and C",
    rank_ties="Descending risk then ascending CVE ID", fusion="RCM first, alternate and skip used CVEs",
    budget_rule="ceil(N * pct / 100)", discovery_auc="Trapezoidal integral of recall over budget fraction",
    reproduction_rtol=2e-6, reproduction_atol=2e-6,
)


@dataclass
class VariantConfig:
    experiment_root: str
    incoming_count: int = 22
    update_seeds: tuple[int, ...] = (43, 44, 45)
    strategies: tuple[str, ...] = STRATEGIES
    primary_budget_pct: int = 5
    report_budgets_pct: tuple[int, ...] = DEFAULT_BUDGETS
    fusion_first_method: str = "rcm"
    run_overrides: dict[str, str] = field(default_factory=dict)
    allow_synthetic_fixture: bool = False


def required_artifacts(root, paths, inventory):
    missing = []
    for path in paths:
        checked_path(root, path.relative_to(root))
        available = path.is_file()
        inventory[str(path.relative_to(root))] = available
        if not available:
            missing.append(str(path))
    require(not missing, "Missing required artifacts:\n" + "\n".join(missing))


def cache_paths(root, identity):
    require(isinstance(identity, str) and bool(re.fullmatch(r"[0-9a-f]{64}", identity)),
            f"Invalid cache identity: {identity}")
    directory = root / "cache" / identity
    return directory / "metadata.json", directory / "arrays.npz"


def source_code():
    repo = Path(__file__).resolve().parents[2]
    revision = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, capture_output=True)
    paths = [*Path(__file__).parent.glob("variant*.py"), Path(__file__).with_name("ranking_variants.py"),
             Path(__file__).with_name("artifacts.py"), repo / "rcm/scoring.py", repo / "rcm/experiments/cache.py",
             repo / "rcm/experiments/metrics.py", repo / "rcm/workflows/score_preupdate.py",
             repo / "scripts/compare_rcm_variants.py", repo / "requirements-analysis.txt",
             repo / "notebooks/compare_rcm_variants_colab.ipynb"]
    return dict(commit=revision.stdout.strip() or None, python=sys.version.split()[0],
                packages={name: version(name) for name in ("numpy", "pandas", "matplotlib", "plotly")},
                files={str(path.relative_to(repo)): file_hash(path) for path in sorted(paths) if path.is_file()})


def check_run_outcomes(run):
    frame = run.frame
    values = dict(eligible_old_tests=int(frame.eligible.sum()), negative_flips=int(frame.negative_flip.sum()),
                  old_to_old_flips=int((frame.category == "old_to_old").sum()),
                  old_to_incoming_flips=int((frame.category == "old_to_incoming").sum()))
    for key, value in values.items():
        require(run.metrics["behavior"].get(key) == value, f"Saved {key} disagrees with outcomes: {run.directory}")
    return values


def save_results(stage, config, scores, orders, ranks, traces, centroids, raw, unit, runs, output):
    print(f"Evaluation: {len(orders)} rankings × {len(runs)} saved runs, {len(scores)} eligible tests; "
          f"k={budget_size(len(scores), config.primary_budget_pct)} at {config.primary_budget_pct}%", flush=True)
    parts = []
    for run in runs:
        print(f"Evaluating {run.strategy}, seed {run.seed}", flush=True)
        parts.append(evaluate_run(run, scores, orders, config.report_budgets_pct))
    tables = {name: pd.concat([part.pop(name) for part in parts], ignore_index=True) for name in list(parts[0])}
    tables.update(frozen_scores=scores, rankings=ranks, fusion_trace=traces, centroid_classes=centroids)

    grouped = ["strategy", "proposed", "comparator", "budget_pct"]
    pair = tables["comparisons"]
    pair_cwe = tables["per_cwe_comparisons"]
    changes = tables["selection_changes"]
    events = changes.loc[changes.event.isin(("gained", "lost"))]
    per_run = ["strategy", "seed", "proposed", "comparator", "budget_pct"]
    dominance_counts = events.groupby([*per_run, "expanded_max_source", "event"]).size().unstack(
        ["expanded_max_source", "event"], fill_value=0)
    dominance_counts = dominance_counts.reindex(
        index=pd.MultiIndex.from_frame(pair[per_run]),
        columns=pd.MultiIndex.from_product([("A", "C", "tie"), ("gained", "lost")]),
        fill_value=0,
    )
    dominance_counts.columns = [f"{source}_{event}" for source, event in dominance_counts.columns]
    dominance = dominance_counts.reset_index()

    require(np.array_equal(dominance.filter(like="_gained").sum(axis=1), pair.gained) and
            np.array_equal(dominance.filter(like="_lost").sum(axis=1), pair.lost), "Dominance counts do not match paired events")
    tables.update(
        dominance_comparisons=dominance,
        named_budget_seed_summary=seed_summary(tables["named_budgets"], ["strategy", "method", "budget_pct"],
                                               [*COUNT_FIELDS, *FLOAT_METRICS]),
        whole_curve_seed_summary=seed_summary(tables["whole_curve"], ["strategy", "method"], list(CURVE_METRICS)),
        paired_seed_summary=seed_summary(pair, grouped, list(PAIR_METRICS)),
        per_cwe_paired_seed_summary=seed_summary(pair_cwe, [*grouped, "cwe_id"], list(PAIR_METRICS[:-1])),
    )
    np.savez_compressed(stage / "centroids.npz", raw_mean=raw, unit_mean=unit)
    compressed = {"discovery_curves", "random_reference", "frozen_scores", "rankings", "fusion_trace", "selection_changes"}
    for name, table in tables.items():
        extension = ".csv.gz" if name in compressed else ".csv"
        compression = {"method": "gzip", "compresslevel": 5} if name in compressed else None
        table.to_csv(stage / f"{name}{extension}", index=False, na_rep="", compression=compression)
    print("Plotting full-resolution curves and primary paired results", flush=True)
    # Matplotlib configuration and font caches stay in this analysis staging directory.
    cache_env = {"MPLCONFIGDIR": str(stage / ".matplotlib"), "XDG_CACHE_HOME": str(stage / ".cache")}
    previous_env = {var: os.environ.get(var) for var in cache_env}
    os.environ.update(cache_env)
    try:
        from .variant_plots import save_figures

        save_figures(tables, stage, config, len(scores))
    finally:
        for var, value in previous_env.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value
    (stage / "findings.md").write_text(build_report(config, len(scores), tables, dominance, len(runs)), encoding="utf-8")
    written = sorted(p.name for p in stage.iterdir() if p.is_file())
    for name in written:
        (stage / name).replace(output / name)
    return written


def analyze(config: VariantConfig):
    root = Path(config.experiment_root).expanduser().resolve()
    require(root.is_dir(), f"Experiment root missing: {root}")
    output = root / "diagnostics" / OUTPUT_NAME
    require(output.resolve() == output and not output.is_symlink(), f"Unsafe diagnostics output path: {output}")
    output.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(output / ".analysis.lock", os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return analyze_locked(config, root, output)


def analyze_locked(config, root, output):
    print(f"Configuration: {root}\nOutput: {output}\nIncoming classes: {config.incoming_count}; "
          f"seeds: {list(config.update_seeds)}; primary budget: {config.primary_budget_pct}%", flush=True)
    status = dict(status="running", output_dir=str(output), checks=[])
    inventory, sources = {}, {}
    write_json(output / "validation.json", status)
    try:
        budgets = list(config.report_budgets_pct)
        require(config.incoming_count == 22, "This comparison is scoped to 22 incoming classes")
        require(set(config.strategies) == set(STRATEGIES) and len(config.strategies) == len(STRATEGIES),
                "Use the three saved strategies")
        require(config.update_seeds and len(set(config.update_seeds)) == len(config.update_seeds),
                "Use distinct update seeds")
        require(config.primary_budget_pct == 5 and budgets == sorted(set(budgets)) and
                {5, 100} <= set(budgets) and all(type(b) is int and 0 <= b <= 100 for b in budgets),
                "Use sorted, distinct integer budgets in [0, 100], including primary 5% and 100%")
        require(config.fusion_first_method == "rcm", "Fusion starts with RCM in this comparison")
        write_json(output / "analysis_config.json", {**asdict(config), "experiment_root": str(root), "output_dir": str(output),
                                                     "methods": METHODS, "scoring_settings": SCORING_SETTINGS})
        required_artifacts(root, [root / name for name in ROOT_FILES], inventory)
        sources["root_sha256"] = {name: file_hash(root / name) for name in ROOT_FILES}
        metadata = {name: read_json(root / name) for name in ROOT_FILES}
        for name, payload in metadata.items():
            require(isinstance(payload, dict), f"Expected JSON object: {root / name}")
        resolved = metadata["resolved_config.json"]
        suite = metadata["suite_status.json"]
        synthetic = suite.get("profile") == "synthetic_artifacts"
        if config.allow_synthetic_fixture or synthetic:
            require(config.allow_synthetic_fixture and synthetic and resolved.get("integration_check_only") is True,
                    "Smoke/integration artifacts rejected; fixture mode accepts the synthetic saved-artifact fixture only")
        v0 = metadata["v0_identity.json"]
        require(v0["identity"]["sha256"] == digest(v0["identity"]["files"]), f"Invalid V0 identity: {root / 'v0_identity.json'}")

        def save_discovery(table):
            table.to_csv(output / "discovered_runs.csv", index=False)
            paths = [Path(row.directory) / name for row in table.itertuples() for name in RUN_FILES]
            required_artifacts(root, paths, inventory)

        print("Discovery: reading run identities", flush=True)
        runs, _ = discover_runs(root, config.update_seeds, config.incoming_count, config.run_overrides,
                                allow_integration=config.allow_synthetic_fixture, on_discovery=save_discovery)
        require(len(runs) == len(STRATEGIES) * len(config.update_seeds), "Required runs are incomplete")
        print("Validation: checking the shared cohort, original labels, manifest and saved outcomes", flush=True)
        validate_cohort(runs, v0)
        status["checks"].append("Run identities, completion checksums, CVE joins, labels, eligibility, V0 predictions, frozen scores and shared provenance")
        records, training_by_strategy = [], {}
        sources["runs"] = []
        for run in runs:
            require(synthetic or not (run.config.get("smoke") or run.metrics.get("smoke")),
                    f"Smoke run rejected: {run.directory}")
            settings = {key: run.config.get(key) for key in ("training", "device")}
            require(settings == training_by_strategy.setdefault(run.strategy, settings),
                    f"Incompatible training settings within {run.strategy}: {run.directory}")
            marker = read_json(run.directory / "complete.json")
            sources["runs"].append(dict(directory=str(run.directory.relative_to(root)), identity=run.identity["identity"],
                                         identity_sha256=file_hash(run.directory / "identity.json"),
                                         complete_sha256=file_hash(run.directory / "complete.json"),
                                         consumed_artifact_sha256={name: marker["artifacts"][name] for name in RUN_FILES[1:4]}))
            records.append(dict(strategy=run.strategy, seed=run.seed, status="validated", **check_run_outcomes(run)))
        pd.DataFrame(records).to_csv(output / "validated_runs.csv", index=False)

        base = runs[0]
        print("Cache loading: resolving the score identity and three frozen cache references", flush=True)
        score_identity = base.metrics["score_identity"]
        score_meta_path, score_npz = cache_paths(root, score_identity)
        required_artifacts(root, [score_meta_path, score_npz], inventory)
        frozen_ids = read_json(score_meta_path)["key"]["frozen"]
        require(set(frozen_ids) == {"old_train", "incoming_train", "old_test"},
                f"Expected old_train, incoming_train, old_test cache identities: {score_meta_path}")
        required_artifacts(root, [p for identity in frozen_ids.values() for p in cache_paths(root, identity)], inventory)
        frozen, meta = resolve_embeddings(root, base, v0)
        replay = base.config["context"]["replay_ids"]
        require(len(replay) == len(set(replay)) and set(replay) <= set(frozen["old_train"]["ids"]),
                "Shared replay IDs differ from the original old training cohort")
        cache_meta = {"subset_scores": meta["score"], **meta["frozen"]}
        sources["caches"] = {
            name: dict(identity=m["identity"], array_sha256=m["array_sha256"],
                       metadata_path=str(cache_paths(root, m["identity"])[0].relative_to(root)))
            for name, m in cache_meta.items()
        }
        frozen_context = meta["frozen"]["old_train"]["key"]["context"]
        sources["v0"] = dict(sha256=v0["identity"]["sha256"], tokenizer=frozen_context["tokenizer"],
                             max_length=frozen_context["max_length"], tokenizer_settings=frozen_context["tokenizer_settings"])
        sources["incoming_selection_sha256"] = digest(base.manifest["incoming_train_ids"])
        sources["replay_ids_sha256"] = digest(replay)
        sources["analysis_code"] = source_code()
        status["checks"].append("Content-addressed cache identity, array checksums, training/selection IDs, labels, checkpoint and tokenizer provenance")
        print("Centroid construction: averaging raw frozen V0 training vectors", flush=True)
        scores, centroids, raw, unit, errors = build_frozen_scores(frozen, base.manifest, base.frame)
        status["max_score_reproduction_error"] = errors
        status["checks"].append("Reproduced saved A, B, RCM2 and closest incoming CWE in the original space")
        del frozen, meta, cache_meta
        print("Rankings: computing eight frozen full-cohort orders once", flush=True)
        orders, ranks, traces = make_rankings(scores)
        with TemporaryDirectory(prefix=".staging-", dir=output) as work:
            status["generated_files"] = save_results(Path(work), config, scores, orders, ranks, traces,
                                                     centroids, raw, unit, runs, output)
        status["checks"].append("Exact budget cardinality, full-budget finding totals, paired gains/losses and dominance accounting")
        status.update(status="complete", eligible_tests=len(scores), method_run_evaluations=len(orders) * len(runs),
                      primary_tests_selected=budget_size(len(scores), config.primary_budget_pct), synthetic_fixture=synthetic)
    except Exception as exc:
        status.update(status="incomplete", error=str(exc))
        (output / "findings.md").write_text(f"# Analysis incomplete\n\n{exc}\n", encoding="utf-8")
        raise
    finally:
        write_json(output / "artifact_availability.json", inventory)
        write_json(output / "source_artifacts.json", sources)
        write_json(output / "validation.json", status)
    print(f"Saved results: {status['method_run_evaluations']} method–run evaluations in {output}", flush=True)
    return status
