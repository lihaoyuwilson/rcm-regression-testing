"""CPU verification for the saved-artifact class sweep and ranking handoff."""
from __future__ import annotations

import ast
import builtins
from dataclasses import replace
from pathlib import Path
import shutil
import socket

import nbformat
import numpy as np
import pandas as pd
import pytest

from rcm.diagnostics.artifacts import OUTCOME_COLUMNS, read_examples
from rcm.diagnostics.final_ranking import (OUTPUT_NAME, FinalRankingConfig, analyze, freeze_rankings, validate_nested_pair)
from rcm.diagnostics.final_ranking_fixture import create_fixture
from rcm.diagnostics.final_ranking_inputs import (COUNTS, REPLAY, Condition, Inventory, discover, load_runs,
                                                 plan_conditions, read_snapshot, validate_matched_runs)
from rcm.diagnostics.final_ranking_metrics import CHALLENGER, FINAL_PAIRS, PRIMARY, TARGETS, evaluate_condition, target_metrics
from rcm.diagnostics.ranking_variants import METHODS
from rcm.diagnostics.variant_evaluation import budget_size, discovery_curve
from rcm.diagnostics.variant_pipeline import DEFAULT_BUDGETS
from rcm.experiments.artifacts import digest, file_hash, mark_complete, read_json, write_json


@pytest.fixture
def saved(tmp_path):
    return create_fixture(tmp_path / "saved")


def load(saved, tmp_path):
    inventory, sources = Inventory(saved), {}
    suite, selected = discover(saved, plan_conditions(), {}, inventory, tmp_path)
    runs, v0 = load_runs(saved, suite, selected, True, inventory, sources)
    return runs, v0, inventory, sources


def freeze(saved, loaded):
    runs, v0, inventory, sources = loaded
    bases, context = validate_matched_runs(runs, v0)
    manifest, splits = read_snapshot(saved, context, v0, inventory, sources)
    frozen, tables, vectors = freeze_rankings(saved, bases, v0, manifest, splits, DEFAULT_BUDGETS, sources, {})
    return frozen, tables, vectors


def run_path(saved, count=3, strategy=REPLAY, seed=43):
    return next((saved / "runs").glob(f"{Condition(count, strategy, seed).prefix}*"))


def attempt(saved):
    return next((saved / "diagnostics" / OUTPUT_NAME).glob("attempt-*"))


def test_plan_only_requires_the_18_unique_saved_conditions():
    conditions = plan_conditions()
    assert len(conditions) == len(set(conditions)) == 18
    for count in (3, 5, 8, 22):
        strategies = {c.strategy for c in conditions if c.incoming_count == count}
        assert strategies == ({REPLAY} if count != 22 else {REPLAY, "full_data_continuation", "fresh_training"})
        assert sum(c.incoming_count == count and c.strategy == REPLAY for c in conditions) == 3
    assert len([c for c in conditions if c.incoming_count == 22]) == 9


def test_frozen_inputs_accept_active_mapping_changes_but_require_the_old_cohort(saved, tmp_path):
    loaded = load(saved, tmp_path)
    runs, v0, *_ = loaded
    bases, _ = validate_matched_runs(runs, v0)
    assert set(bases) == set(COUNTS)
    assert all(not set(OUTCOME_COLUMNS) & set(run.frame) for run in runs.values())
    assert bases[3].manifest["cwe_to_active_id"] != bases[5].manifest["cwe_to_active_id"]
    assert bases[3].metrics["score_identity"] != bases[5].metrics["score_identity"]
    rival = bases[5]
    context = rival.config["context"]
    for field in ("v0", "data", "tokenizer_settings", "replay_ids"):
        original = context[field]
        context[field] = "changed"
        with pytest.raises(ValueError, match="Incompatible"):
            validate_matched_runs(runs, v0)
        context[field] = original
    original = rival.config["training"]
    rival.config["training"] = {**original, "batch_size": 7}
    with pytest.raises(ValueError, match="training"):
        validate_matched_runs(runs, v0)
    rival.config["training"] = original
    rival.frame = rival.frame.assign(old_prediction=0)
    with pytest.raises(ValueError, match="old cohort or V0 scores"):
        validate_matched_runs(runs, v0)


def test_only_active_training_rows_build_remapped_centroids_and_verify_nesting(saved, tmp_path):
    loaded = load(saved, tmp_path)
    frozen, tables, vectors = freeze(saved, loaded)
    assert tables["nesting_checks"][0][["nested_classes", "softmax_invariant", "old_margin_invariant",
                                       "A_nondecreasing", "rcm3_nondecreasing"]].all().all()
    run = loaded[0][Condition(3, REPLAY, 43)]
    manifest = run.manifest
    metadata = read_json(saved / "cache" / run.metrics["score_identity"] / "metadata.json")
    incoming_id = metadata["key"]["frozen"]["incoming_train"]
    with np.load(saved / "cache" / incoming_id / "arrays.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    mask = np.isin(arrays["ids"], manifest["incoming_train_ids"])
    assert 0 < mask.sum() < len(mask)
    for row in tables["centroid_classes"][0].query("group == 'incoming'").itertuples():
        assert row.active_label != row.original_label
        assert row.original_label == manifest["active_to_original"][str(row.active_label)]
        selected = arrays["embeddings"][mask & (arrays["labels"] == row.original_label)]
        np.testing.assert_array_equal(vectors["c3_raw"][row.vector_row], selected.mean(axis=0))
    low, high = frozen[3], frozen[5]
    artificial = replace(high, test_scores=high.test_scores.assign(A=-2))
    with pytest.raises(ValueError, match="A decreased"):
        validate_nested_pair(3, 5, low, artificial)
    changed_rows = {**high.selected_ids, next(iter(low.selected_ids)): {"different training row"}}
    actual = validate_nested_pair(3, 5, low, replace(artificial, selected_ids=changed_rows))
    assert not actual["identical_shared_training_rows"] and actual["A_nondecreasing"] is None
    nonnested = high.selected_ids.copy()
    del nonnested[next(iter(low.selected_ids))]
    with pytest.raises(ValueError, match="not nested"):
        validate_nested_pair(3, 5, low, replace(high, selected_ids=nonnested))
    with pytest.raises(ValueError, match="old_margin"):
        validate_nested_pair(3, 5, low, replace(high, test_scores=high.test_scores.assign(old_margin=0)))


def test_shared_rankings_and_events_use_matched_full_prefixes(saved, tmp_path):
    loaded = load(saved, tmp_path)
    frozen, _, _ = freeze(saved, loaded)
    runs = loaded[0]
    keys = [Condition(22, strategy, seed) for strategy, seed in ((REPLAY, 43), ("fresh_training", 44))]
    rank = frozen[22]
    assert len(rank.orders) == len(METHODS)
    for key in keys:
        run = runs[key]
        original = rank.scores.copy(deep=True)
        read_examples(run, frozen=run.frame)
        result = evaluate_condition(key, run, rank.scores, rank.orders, DEFAULT_BUDGETS)
        pd.testing.assert_frame_equal(original, rank.scores)
        n = len(rank.scores)
        for method, order in rank.orders.items():
            curve = result["discovery_curves"].query("method == @method")
            np.testing.assert_array_equal(curve.tests_selected, np.arange(n + 1))
            np.testing.assert_allclose(curve.actual_budget_pct, 100 * np.arange(n + 1) / n)
            outcomes = run.frame.loc[rank.scores.index[order]].category.to_numpy()
            for pct in DEFAULT_BUDGETS:
                k = budget_size(n, pct)
                budget = result["named_budgets"].query("method == @method and budget_pct == @pct").iloc[0]
                assert budget.tests_selected == k
                for subtype in ("old_to_old", "old_to_incoming"):
                    assert budget[f"{subtype}_found"] == np.count_nonzero(outcomes[:k] == subtype)
        paired, events = result["comparisons"], result["selection_changes"]
        assert len(paired) == 9 * len(DEFAULT_BUDGETS)
        assert set(zip(paired.proposed, paired.comparator)) == set(FINAL_PAIRS)
        assert (paired.additional_regressions == paired.gained - paired.lost).all()
        assert len(events) == int(paired[["gained", "lost", "new_nonregressing"]].sum().sum())
        first = result["per_cwe"].query("method == @PRIMARY and budget_pct == 5")
        assert first.cwe_tests_selected.sum() == budget_size(n, 5)
        assert first.held_out_old_tests.sum() == len(run.frame)


@pytest.mark.parametrize("categories, target", [
    ([], None), (["still_correct"] * 3, None), (["old_to_old"] * 3, (2, 3, 3, 3)),
])
def test_targets_edge_cases(categories, target):
    result = target_metrics(discovery_curve(categories))
    values = [result[f"tests_for_{pct}pct_recall"] for pct in TARGETS]
    if target is None:
        assert pd.isna(values).all()
        assert pd.isna(result["discovery_auc"])
    else:
        assert tuple(values) == target
        assert result["discovery_auc"] == pytest.approx(0.5)


@pytest.mark.parametrize("outcomes", ["empty", "zero", "positive"])
def test_new_metrics_keep_nulls_and_zero_regression_classes(tmp_path, outcomes):
    saved = create_fixture(tmp_path / "saved", outcomes=outcomes)
    loaded = load(saved, tmp_path)
    frozen, _, _ = freeze(saved, loaded)
    condition = Condition(3, REPLAY, 43)
    run = loaded[0][condition]
    rank = frozen[3]
    read_examples(run, frozen=run.frame)
    tables = evaluate_condition(condition, run, rank.scores, rank.orders, DEFAULT_BUDGETS)
    named = tables["named_budgets"]
    assert tables["per_cwe"].cwe_id.nunique() == len(run.manifest["old_cwes"])
    assert named.old_to_incoming_recall.isna().all()
    if outcomes == "empty":
        assert named.tests_selected.eq(0).all() and named.selection_precision.isna().all()
        assert tables["comparisons"].selected_set_jaccard.isna().all()
    if outcomes != "positive":
        assert named.regression_recall.isna().all()
        assert tables["whole_curve"].discovery_auc.isna().all()
        assert tables["comparisons"].recall_difference_pp.isna().all()
    else:
        assert named.selection_precision.eq(1).all() and named.regressions_found.eq(named.tests_selected).all()


@pytest.mark.parametrize("defect, kind, message", [
    ("missing_run", "unavailable", "identity.json"),
    ("missing_csv", "unavailable", "old_test_regressions.csv"),
    ("corrupt_identity", "incompatible", "identity.json"),
    ("bad_hash", "incompatible", "Completion checksum mismatch"),
    ("ambiguous", "ambiguous", "Ambiguous required run"),
    ("missing_cache", "unavailable", "arrays.npz"),
    ("bad_cache", "incompatible", "Cache checksum mismatch"),
    ("bad_split", "incompatible", "Split snapshot checksum mismatch"),
    ("val_centroid", "incompatible", "active incoming training IDs"),
    ("bad_outcome", "incompatible", "Invalid updated_prediction_cwe"),
])
def test_incomplete_inputs_report_condition_and_path(saved, defect, kind, message):
    directory = run_path(saved)
    score_id = read_json(directory / "metrics.json")["score_identity"]
    path = directory / "old_test_regressions.csv"
    if defect == "missing_run":
        shutil.rmtree(directory)
    elif defect == "missing_csv":
        path.unlink()
    elif defect == "corrupt_identity":
        (directory / "identity.json").write_text("{")
    elif defect == "bad_hash":
        path.write_text(path.read_text() + "\n")
    elif defect == "ambiguous":
        shutil.copytree(directory, directory.with_name(directory.name + "-duplicate"))
    elif defect == "missing_cache":
        (saved / "cache" / score_id / "arrays.npz").unlink()
    elif defect == "bad_cache":
        (saved / "cache" / score_id / "arrays.npz").write_bytes(b"broken")
    elif defect == "bad_split":
        next((saved / "data_manifests").glob("*/val.csv")).write_text("broken")
    elif defect == "val_centroid":
        cache = saved / "cache" / score_id
        metadata = read_json(cache / "metadata.json")
        key = metadata["key"]
        chosen = key["incoming_train_ids"][0]
        invalid = chosen.replace("train-", "val-")
        key["incoming_train_ids"][0] = invalid
        incoming = saved / "cache" / key["frozen"]["incoming_train"]
        incoming_meta = read_json(incoming / "metadata.json")
        for row in incoming_meta["key"]["rows"]:
            if row["cve_id"] == chosen:
                row["cve_id"] = invalid
        incoming_id = digest(incoming_meta["key"])
        wrong_incoming = incoming.with_name(incoming_id)
        wrong_incoming.mkdir()
        with np.load(incoming / "arrays.npz", allow_pickle=False) as arrays:
            changed = {name: arrays[name] for name in arrays.files}
        changed["ids"][changed["ids"] == chosen] = invalid
        np.savez_compressed(wrong_incoming / "arrays.npz", **changed)
        write_json(wrong_incoming / "metadata.json", dict(incoming_meta, identity=incoming_id,
                   array_sha256=file_hash(wrong_incoming / "arrays.npz")))
        key["frozen"]["incoming_train"] = incoming_id
        wrong_id = digest(key)
        wrong_cache = cache.with_name(wrong_id)
        shutil.copytree(cache, wrong_cache)
        write_json(wrong_cache / "metadata.json", dict(metadata, identity=wrong_id))
        for seed in (43, 44, 45):
            branch = run_path(saved, seed=seed)
            payload = read_json(branch / "identity.json")
            context = payload["config"]["context"]
            manifest = context["active_mapping"]
            manifest["incoming_train_ids"] = key["incoming_train_ids"]
            context["score_identity"] = wrong_id
            payload["identity"] = digest(dict(schema=1, config=payload["config"]))
            write_json(branch / "identity.json", payload)
            write_json(branch / "active_manifest.json", manifest)
            metrics = read_json(branch / "metrics.json")
            write_json(branch / "metrics.json", dict(metrics, score_identity=wrong_id))
            mark_complete(branch, payload["identity"], ["metrics.json", "active_manifest.json", path.name])
    else:
        frame = pd.read_csv(path)
        frame.loc[0, "updated_prediction_cwe"] = "invalid"
        frame.to_csv(path, index=False)
        identity = read_json(directory / "identity.json")["identity"]
        mark_complete(directory, identity, ["metrics.json", "active_manifest.json", path.name])
    with pytest.raises(ValueError, match=message):
        analyze(FinalRankingConfig(str(saved), allow_synthetic_fixture=True))
    output = attempt(saved)
    status = read_json(output / "validation.json")
    assert status["status"] == "incomplete" and status["error_kind"] == kind
    assert message in status["error"] and str(saved) in status["error"]
    assert (output / "discovered_runs.csv").is_file()
    assert not (output / "ranking_handoff.json").exists()


def test_override_checks_identity_and_still_checks_hashes(saved, tmp_path):
    path = run_path(saved)
    other = run_path(saved, count=5)
    plan = plan_conditions()
    key = Condition(3, REPLAY, 43).key
    with pytest.raises(ValueError, match="does not match|Override identity differs"):
        discover(saved, plan, {key: other.name}, Inventory(saved), tmp_path)
    duplicate = path.with_name(path.name + "-duplicate")
    shutil.copytree(path, duplicate)
    suite, selected = discover(saved, plan, {key: duplicate.name}, Inventory(saved), tmp_path)
    assert selected[Condition(3, REPLAY, 43)][0] == duplicate
    (duplicate / "old_test_regressions.csv").write_text("bad.csv")
    with pytest.raises(ValueError, match="Completion checksum mismatch"):
        load_runs(saved, suite, selected, True, Inventory(saved), {})


def test_full_cpu_demonstration_keeps_source_and_older_diagnostics(saved, monkeypatch):
    actual_import = builtins.__import__

    def guard_import(name, *args, **kwargs):
        assert name.split(".")[0] not in ("torch", "transformers", "datasets", "huggingface_hub")
        assert name not in ("rcm.experiments.suite", "rcm.experiments.training")
        return actual_import(name, *args, **kwargs)

    def offline(*args, **kwargs):
        pytest.fail("The saved-artifact analysis attempted network access")

    monkeypatch.setattr(builtins, "__import__", guard_import)
    monkeypatch.setattr(socket, "create_connection", offline)
    monkeypatch.setattr(socket.socket, "connect", offline)
    legacy = saved / "diagnostics" / "rcm_variants_c22" / "findings.md"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("Previous c22 results")
    previous = saved / "diagnostics" / OUTPUT_NAME / "attempt-previous" / "findings.md"
    previous.parent.mkdir(parents=True)
    previous.write_text("Previous final results")
    before = {p: file_hash(p) for p in saved.rglob("*") if p.is_file()}
    status = analyze(FinalRankingConfig(str(saved), allow_synthetic_fixture=True))
    output = Path(status["output_dir"])
    assert status["status"] == "complete" and status["method_run_evaluations"] == 144
    assert all(file_hash(path) == checksum for path, checksum in before.items())
    assert all(p in before or p.is_relative_to(output) for p in saved.rglob("*") if p.is_file())
    assert len(list(output.glob("*.png"))) == len(list(output.glob("*.html"))) == 11
    assert "Plotly.newPlot" in (output / "replay_sweep_recall_at_5.html").read_text()
    curves = pd.read_csv(output / "discovery_curves.csv.gz")
    assert len(curves) == 144 * (status["eligible_tests"] + 1)
    orders = pd.read_csv(output / "rankings.csv.gz")
    assert len(orders) == 4 * 8 * status["eligible_tests"]
    matched = pd.read_csv(output / "paired_replay_count_effects.csv")
    assert set(matched.seed) == {43, 44, 45} and set(matched.reference_incoming_count) == {22}
    handoff = read_json(output / "ranking_handoff.json")
    assert handoff["primary_method"] == PRIMARY and handoff["challenger"] == CHALLENGER
    assert "establish replay fractions" in handoff["replay_limit"]
    assert "train-CWE-" not in str(handoff) and "test-CWE-" not in str(handoff)


def test_colab_schema_syntax_and_branch():
    path = Path("notebooks/final_ranking_robustness_colab.ipynb")
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
    code = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
    assert 'REPO_REF = "codex/final-ranking-robustness"' in code
    assert "drive.mount" in code and "userdata.get" in code and "requirements-analysis.txt" in code
    assert "scripts.final_ranking_robustness" in code and "scripts.run_experiments" not in code
    assert all(cell.execution_count is None for cell in notebook.cells if cell.cell_type == "code")
