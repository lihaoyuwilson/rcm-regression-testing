"""Artifact-only orchestration. All writes stay in diagnostics/rcm_advantage_c22."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import importlib.metadata
import subprocess
import sys
import os

import numpy as np
import pandas as pd

from rcm.experiments.artifacts import read_json, write_json, file_hash
from .artifacts import (STRATEGIES, discover_runs, validate_cohort, resolve_embeddings, require)
from .analysis import (detection_tables, seed_summary, replay_transitions, shared_projection,
                       strategy_change_table)


@dataclass
class AnalysisConfig:
    experiment_root: str
    incoming_count: int = 22
    update_seeds: list[int] = field(default_factory=lambda: [43, 44, 45])
    display_seed: int = 43
    budget_pct: float = 5
    projection_seed: int = 42
    run_overrides: dict[str, str] = field(default_factory=dict)
    class_focus: str | None = None
    allow_integration: bool = False
    allow_inference_fallback: bool = False


def save_table(output, name, table):
    table.to_csv(output / f"{name}.csv", index=False)
    # pandas emits JSON null for NaN, without non-standard JSON tokens.
    (output / f"{name}.json").write_text(table.to_json(orient="records", indent=2) + "\n", encoding="utf-8")


def markdown_table(df):
    if df.empty:
        return "No defined rows.\n"
    def fmt(v):
        return "null" if pd.isna(v) else f"{v:.4g}" if isinstance(v, float) else str(v).replace("|", "\\|")
    return "| " + " | ".join(df.columns) + " |\n| " + " | ".join(["---"] * len(df.columns)) + " |\n" + "\n".join("| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)) + "\n"


def compare_saved_metrics(runs, overall, budget):
    rows = []
    for run in runs:
        current = overall.loc[(overall.strategy == run.strategy) & (overall.seed == run.seed)].iloc[0]
        checks = [("eligible_old_tests", run.metrics["behavior"].get("eligible_old_tests"), current.eligible_tests),
                  ("negative_flips", run.metrics["behavior"].get("negative_flips"), current.negative_flips)]
        for method in ("rcm", "softmax"):
            saved = run.metrics["ranking"][method]
            checks.extend([(method + "_eligible_tests", saved.get("eligible_tests"), current.eligible_tests),
                           (method + "_negative_flips", saved.get("negative_flips"), current.negative_flips)])
            for record in saved.get("budgets", []):
                if np.isclose(record["budget_pct"], budget):
                    checks.extend([(method + "_recall", record["recall"], current[method + "_recall"]),
                                   (method + "_found", record["regressions_found"], current[method + "_found"]),
                                   (method + "_selected", record["tests_selected"], current.tests_selected)])
        for category, field in (("old_to_old", "old_to_old_flips"), ("old_to_incoming", "old_to_incoming_flips")):
            checks.append((field, run.metrics["behavior"].get(field), int((run.frame.category == category).sum())))
        for metric, saved, observed in checks:
            match = (saved is None and pd.isna(observed)) or (saved is not None and not pd.isna(observed) and np.isclose(saved, observed, atol=1e-10, rtol=0))
            rows.append(dict(strategy=run.strategy, seed=run.seed, metric=metric, saved=saved, recomputed=observed,
                             matches=bool(match), explanation=None if match else
                             "Saved metric disagrees with CSV recomputation using eligible-only, descending risk, CVE-ID ties, and ceiling budget. Inspect artifact provenance/metric version; cause is not inferred."))
    return pd.DataFrame(rows)


def findings(config, output, overall, subtype_summary, transitions, changes, warnings):
    lines = ["# RCM advantage diagnostics", "", "**SYNTHETIC INTEGRATION CHECK — not scientific results.**" if config.allow_integration else "Artifact-only observational analysis; no training or model inference.", "",
             f"Budget: {config.budget_pct}% of the entire eligible cohort; risk descending, CVE ID ascending for ties.", ""]
    summary = seed_summary(overall, ["strategy"], ["negative_flips", "rcm_recall", "softmax_recall", "recall_difference_pp"])
    lines += ["## Overall detection", "", markdown_table(summary),
              "Recall is a fraction; differences and weighted contributions are percentage points. SD is sample SD across update seeds, not a confidence interval. Defined run counts are saved beside each mean.", "",
              "## Do RCM-prioritized replay regressions stop regressing?", ""]
    for seed in config.update_seeds:
        df = transitions.loc[transitions.seed == seed]
        for strategy in STRATEGIES[1:]:
            name = strategy + "_transition"
            counts = df[name].value_counts() if name in df else pd.Series(dtype=int)
            denominator = len(df)
            lines.append(f"- Seed {seed}, {strategy}: {int(counts.get('become_correct', 0))}/{denominator} selected replay regressions become correct; "
                         f"{int(counts.get('same_regression_type', 0))} keep their subtype; {int(counts.get('change_regression_type', 0))} change subtype; "
                         f"{int(counts.get('unavailable', 0))} unavailable. " +
                         ("No selected replay regressions: transition proportion undefined." if not denominator else
                          "These are the same CVEs, matched by ID; the denominator is conditional on replay regression and RCM selection."))
    lines += ["", "Nonzero corrections support the descriptive hypothesis for those examples. Counts across seeds reuse CVEs and must not be treated as independent samples.", "",
              "## Regression mixture and within-type performance", "", markdown_table(subtype_summary), "",
              "Per run, overall RCM–Softmax recall difference = sum(subtype share × subtype recall difference). `recall_decomposition` saves each product and the exact residual is checked before plotting.", "",
              "The additional paired comparison below attributes the change relative to replay symmetrically: mixture effect = Δshare × mean(within-type difference), within-type effect = Δ(within-type difference) × mean(share), summed over types. The two effects add to the observed change; this is an algebraic description, not causal identification.", "",
              markdown_table(changes)]
    for strategy in STRATEGIES[1:]:
        data = changes.loc[changes.strategy == strategy]
        if data.empty:
            lines.append(f"{strategy}: paired strategy comparison unavailable.")
            continue
        for field, description in (("advantage_change_pp", "total advantage change"), ("mixture_effect_pp", "mixture component"), ("within_type_effect_pp", "within-type component")):
            values = data[field].dropna()
            if len(values):
                direction = "reduces" if values.mean() < 0 else "increases" if values.mean() > 0 else "does not change"
                lines.append(f"{strategy}: {description} {direction} RCM's relative recall on average ({values.mean():.3f} pp; seed range {values.min():.3f} to {values.max():.3f}; n={len(values)})." +
                             (" Seeds disagree on direction." if values.min() < 0 < values.max() else ""))
            else:
                lines.append(f"{strategy}: {description} is undefined because a required denominator is zero or a paired run is absent.")
    lines += ["", "Zero subtype denominators produce null subtype recalls. An absent subtype contributes zero when total regressions are positive; no regressions makes overall recall and decomposition null. Symmetric mixture attribution remains null if a subtype is absent in either run.", "",
              "## Geometry and uncertainty", "", "The shared map uses frozen V0 final hidden-state CLS embeddings and training-only centroids. PCA fits normalized old and selected incoming training vectors once, then transforms normalized test vectors and normalized means of original training vectors. Class focus never changes metrics or refits PCA.", "",
              "The map is projected pre-update geometry: distances in 2D approximate original geometry, and apparent overlap is not proof of a mechanism. It does not show V0→V1 representation movement; similarity calculations remain in the original embedding space. Training strategy, class mixture, optimization, and convergence can all affect observed outcomes. Three update seeds provide limited uncertainty information; these diagnostics cannot establish causation.", "",
              "## Availability and validation notes", ""]
    lines.extend("- " + warning for warning in warnings)
    if not warnings:
        lines.append("All required artifacts available and validation checks passed.")
    lines += ["", "See `validation.json`, `artifact_availability.json`, `saved_metric_comparison.csv`, and `source_artifacts.json` for audit details."]
    (output / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze(config: AnalysisConfig):
    root = Path(config.experiment_root).expanduser().resolve()
    require(root.is_dir(), f"Experiment root missing: {root}")
    output = root / "diagnostics" / "rcm_advantage_c22"
    require(not output.is_symlink() and output.resolve().is_relative_to(root), "Diagnostics output escapes experiment root")
    require(config.incoming_count > 0 and len(set(config.update_seeds)) == len(config.update_seeds) and bool(config.update_seeds), "Invalid count/seeds")
    require(config.display_seed in config.update_seeds, "Display seed must be among update seeds")
    output.mkdir(parents=True, exist_ok=True)
    print(f"Resolved experiment root: {root}\nResolved diagnostics output: {output}", flush=True)
    write_json(output / "analysis_config.json", asdict(config))
    availability, warnings, sources = [], [], {}
    validation = dict(status="running", checks=[], warnings=warnings)
    def available(path, affected, required=True):
        path = Path(path)
        ok = path.is_file()
        availability.append(dict(path=str(path), available=ok, affected_visual=affected, required=required))
        if ok:
            sources[str(path)] = file_hash(path)
        else:
            message = f"Missing {path}; affects {affected}"
            warnings.append(message)
            print(message, flush=True)
        return ok
    try:
        top = [available(root / name, "all" if name in ("resolved_config.json", "suite_status.json", "v0_identity.json") else "audit context", name in ("resolved_config.json", "suite_status.json", "v0_identity.json")) for name in
               ("resolved_config.json", "suite_status.json", "v0_identity.json", "resolved_paths.json", "summary/individual.json", "summary/aggregate.json")]
        require(all(top[:3]), "Required root artifacts missing; see artifact_availability.json")
        runs, discovered = discover_runs(root, config.update_seeds, config.incoming_count, config.run_overrides, config.allow_integration)
        save_table(output, "discovered_runs", discovered)
        for row in discovered.itertuples():
            directory = Path(row.directory)
            for name in ("identity.json", "active_manifest.json", "old_test_regressions.csv", "metrics.json", "complete.json"):
                available(directory / name, "rank, detection, embedding map")
        v0 = read_json(root / "v0_identity.json")
        validate_cohort(runs, v0)
        require(config.class_focus is None or config.class_focus in runs[0].manifest["cwe_to_active_id"], "Unknown focus CWE")
        validation["checks"].append("Unique IDs, CWE/label mappings, flags, equal cohorts, frozen scores, incoming selections, V0 and scoring provenance")
        ranked, overall, subtypes, decomposition = detection_tables(runs, config.budget_pct)
        n, k = int(overall.iloc[0].eligible_tests), int(overall.iloc[0].tests_selected)
        print(f"Selected budget from artifacts: n={n}, k={k} at {config.budget_pct}%", flush=True)
        if n != 10324 or (config.budget_pct == 5 and k != 517):
            warnings.append(f"Earlier reference was 10,324 eligible / 517 at 5%; files contain {n} eligible / {k} selected at {config.budget_pct}%. Files determine all denominators.")
        comparison = compare_saved_metrics(runs, overall, config.budget_pct)
        save_table(output, "saved_metric_comparison", comparison)
        if not comparison.matches.all():
            warnings.append("Saved metrics disagree with recomputation; see saved_metric_comparison.csv. Plots use validated per-example CSV outcomes. The cause cannot be established from the metrics alone.")
        print(f"Saved metric comparison: {int(comparison.matches.sum())}/{len(comparison)} match", flush=True)
        transitions = replay_transitions(ranked)
        subtype_summary = seed_summary(subtypes, ["strategy", "method", "subtype"], ["total_regressions", "regressions_found", "subtype_recall", "subtype_share", "overall_recall_contribution"])
        delta_summary = seed_summary(decomposition, ["strategy", "subtype"], ["subtype_recall_difference_pp", "weighted_difference_pp", "subtype_share"])
        changes = strategy_change_table(decomposition)
        for name, table in (("overall_detection", overall), ("subtype_detection", subtypes), ("recall_decomposition", decomposition),
                             ("subtype_seed_summary", subtype_summary), ("paired_difference_seed_summary", delta_summary),
                             ("replay_rcm_transitions", transitions), ("strategy_change_decomposition", changes),
                             ("overall_seed_summary", seed_summary(overall, ["strategy"], ["rcm_recall", "softmax_recall", "recall_difference_pp"]))):
            save_table(output, name, table)
        rank_rows = []
        for (strategy, seed), df in ranked.items():
            rank_rows.append(df.assign(strategy=strategy, seed=seed))
        save_table(output, "ranked_outcomes", pd.concat(rank_rows, ignore_index=True))
        validation["checks"].append("Full-cohort selections, per-run counts/recall recomputation, exact within-run and paired between-strategy decompositions")
        os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
        os.environ.setdefault("XDG_CACHE_HOME", str(output / ".runtime-cache"))
        from .plots import rank_figure, performance_figure, embedding_figure
        rank_figure(ranked, overall, config.update_seeds, config.display_seed, output, integration=config.allow_integration)
        performance_figure(subtypes, decomposition, overall, output, integration=config.allow_integration)
        # Only the third visual depends on the large embedding caches. Save the
        # first two and all their tables before attempting this stage.
        score_identity = runs[0].metrics["score_identity"]
        score_directory = root / "cache" / score_identity
        cache_ok = False
        try:
            cache_ok = all([available(score_directory / p, "embedding map") for p in ("metadata.json", "arrays.npz")])
            if cache_ok:
                meta = read_json(score_directory / "metadata.json")
                for identity in meta["key"]["frozen"].values():
                    # Validate identities before constructing any referenced path.
                    import re
                    require(bool(re.fullmatch(r"[0-9a-f]{64}", identity)), "Invalid frozen cache identity")
                    for name in ("metadata.json", "arrays.npz"):
                        cache_ok = available(root / "cache" / identity / name, "embedding map") and cache_ok
            if cache_ok:
                frozen, metadata = resolve_embeddings(root, runs[0], v0)
                coords, centroids, settings = shared_projection(frozen, runs[0].manifest, next(iter(ranked.values())).index,
                                                               config.projection_seed, runs[0].frame)
                embedding_figure(ranked, coords, centroids, settings, config.update_seeds, config.display_seed, output, config.class_focus, integration=config.allow_integration)
                save_table(output, "projection_coordinates", coords)
                save_table(output, "projection_centroids", centroids)
                write_json(output / "projection_settings.json", settings)
                write_json(output / "cache_identities.json", metadata)
                validation["checks"].append("Content-addressed cache identities/checksums, checkpoint/tokenizer/schema, sample/label alignment, dimensions, training-only centroids and score reproduction; one PCA reused")
        except (ValueError, KeyError, OSError) as exc:
            cache_ok = False
            warnings.append(f"Embedding map blocked by invalid/missing artifacts: {exc}")
        if not cache_ok:
            if config.allow_inference_fallback:
                warnings.append("Inference fallback was requested, but this implementation is deliberately artifact-only. Restore exact frozen V0 caches; no checkpoint was downloaded or substituted and no model was initialized.")
            warnings.append("Embedding map unavailable; rank and detection analyses have been preserved.")
            # Replace any stale map from a previous invocation with an explicit blocker.
            import plotly.graph_objects as go
            from .plots import save_html
            fig = go.Figure()
            fig.add_annotation(text="Embedding map unavailable. See artifact_availability.json and validation.json.<br>Restore exact frozen V0 caches; no inference or training was performed.", showarrow=False)
            save_html(fig, output / "frozen_embedding_map.html")
            for seed in config.update_seeds:
                (output / f"frozen_embedding_map_seed{seed}.png").unlink(missing_ok=True)
            for name in ("projection_coordinates.csv", "projection_coordinates.json", "projection_centroids.csv", "projection_centroids.json", "projection_settings.json", "cache_identities.json"):
                (output / name).unlink(missing_ok=True)
        validation["status"] = "complete" if cache_ok and len(runs) == 3 * len(config.update_seeds) else "partial"
        validation["saved_metric_matches"] = bool(comparison.matches.all())
        if not comparison.matches.all():
            validation["status"] = "partial"
        findings(config, output, overall, subtype_summary, transitions, changes, warnings)
        for warning in warnings:
            print("Validation note:", warning, flush=True)
        print(f"Analysis {validation['status']}; saved figures, tables and findings: {output}", flush=True)
        return dict(output_dir=str(output), **validation)
    except Exception as exc:
        validation["status"] = "failed"
        validation["error"] = str(exc)
        (output / "findings.md").write_text(f"# Analysis blocked\n\n{exc}\n\nSee validation.json and artifact_availability.json. No model or suite was initialized.\n", encoding="utf-8")
        raise
    finally:
        write_json(output / "artifact_availability.json", availability)
        write_json(output / "validation.json", validation)
        repo = Path(__file__).resolve().parents[2]
        revision = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, capture_output=True)
        versions = {}
        for name in ("numpy", "pandas", "scikit-learn", "plotly", "matplotlib"):
            versions[name] = importlib.metadata.version(name)
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], text=True, capture_output=True)
        analysis_sources = list((repo / "rcm" / "diagnostics").glob("*.py")) + [repo / "scripts/visualize_regressions.py", repo / "notebooks/inspect_rcm_advantage_colab.ipynb", repo / "requirements-analysis.txt"]
        write_json(output / "source_artifacts.json", dict(sha256=sources, repository_commit=revision.stdout.strip(), repository_dirty=bool(dirty.stdout.strip()),
                   analysis_source_sha256={str(p.relative_to(repo)): file_hash(p) for p in analysis_sources},
                   python=sys.version, dependencies=versions))
        # Inventory includes preserved files; validation status governs whether
        # they are current, particularly after a blocked core validation.
        write_json(output / "output_inventory.json", dict(status=validation["status"], note="May include files preserved from earlier invocations; consult validation status before interpretation.",
                   files={p.name: file_hash(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != "output_inventory.json"}))
