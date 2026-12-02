"""CPU-only scoring, full-budget evaluation, and saved artifact tests."""
from __future__ import annotations

import ast
import builtins
from dataclasses import replace
from pathlib import Path
import shutil

import nbformat
import numpy as np
import pandas as pd
import pytest

from rcm.diagnostics.artifacts import discover_runs, resolve_embeddings, validate_cohort
from rcm.diagnostics.fixture import create_saved_fixture
from rcm.diagnostics.ranking_variants import METHODS, alternating_order, build_frozen_scores, make_rankings, score_components
from rcm.diagnostics.variant_evaluation import (budget_size, discovery_curve, evaluate_run, paired_selection,
                                                 random_reference, seed_summary, summarize_curve)
from rcm.diagnostics.variant_pipeline import OUTPUT_NAME, VariantConfig, analyze
from rcm.experiments.artifacts import file_hash, read_json, write_json
from rcm.scoring import score_rcm


@pytest.fixture
def saved(tmp_path):
    return create_saved_fixture(tmp_path / "saved")


@pytest.fixture
def loaded(saved):
    runs, _ = discover_runs(saved, allow_integration=True)
    v0 = read_json(saved / "v0_identity.json")
    validate_cohort(runs, v0)
    frozen, _ = resolve_embeddings(saved, runs[0], v0)
    return runs, frozen


def test_components_exclude_true_centroid_and_preserve_negative_scores():
    embeddings = [[1, 0], [0, 1], [-1, 0]]
    old = [[1, 0], [0, 3], [0, 1]]
    incoming = [[0, -1], [0, -2], [-1, 0]]
    result = score_components(embeddings, [8, 8, 8], old, [8, 4, 2], incoming, [30, 20, 50])
    np.testing.assert_array_equal(result["A"], [0, 0, 1])
    np.testing.assert_array_equal(result["B"], [1, 0, -1])
    np.testing.assert_array_equal(result["C"], [0, 1, 0])
    np.testing.assert_array_equal(result["closest_old_label"], [2, 2, 2])
    np.testing.assert_array_equal(result["closest_incoming_label"], [20, 50, 50])
    np.testing.assert_array_equal(result["expanded_max_source"], ["tie", "C", "A"])
    np.testing.assert_array_equal(result["rcm3"], [-1, 1, 2])
    np.testing.assert_array_equal(result["rcm3"], np.maximum(result["rcm2"], result["old_margin"]))
    np.testing.assert_allclose(result["rcm2"], result["max_competitor_only"] - result["B"]
                               - np.maximum(0, result["C"] - result["A"]))
    previous = score_rcm(embeddings, [8, 8, 8], old, [8, 4, 2], incoming, [30, 20, 50])
    np.testing.assert_array_equal(result["rcm2"], previous["rcm"])


def test_all_required_centroids_must_be_valid():
    with pytest.raises(ValueError, match="At least two old"):
        score_components([[1, 0]], [0], [[1, 0]], [0], [[0, 1]], [2])
    with pytest.raises(ValueError, match="Zero-norm"):
        score_components([[1, 0]], [0], [[1, 0], [0, 0]], [0, 1], [[0, 1]], [2])
    with pytest.raises(ValueError, match="Zero-norm"):
        score_components([[1, 0]], [0], [[1, 0], [0, 1]], [0, 1], [[0, 0]], [2])
    with pytest.raises(ValueError, match="Missing true old class"):
        score_components([[1, 0]], [3], [[1, 0], [0, 1]], [0, 1], [[0, 1]], [2])


def test_centroids_use_raw_training_embeddings_and_remap_original_labels(loaded):
    runs, frozen = loaded
    base = runs[0]
    scores, classes, raw, unit, errors = build_frozen_scores(frozen, base.manifest, base.frame)
    np.testing.assert_allclose(scores.rcm2, base.frame.loc[scores.index, "rcm"], atol=2e-6)
    assert max(errors.values()) < 2e-6
    assert len(scores) == base.frame.eligible.sum()
    for row in classes.itertuples():
        cache = frozen["old_train" if row.group == "old" else "selected_incoming"]
        examples = cache["embeddings"][cache["labels"] == row.original_label]
        mean = examples.mean(axis=0).astype(np.float64)
        np.testing.assert_array_equal(raw[row.vector_row], mean)
        np.testing.assert_allclose(unit[row.vector_row], mean / np.linalg.norm(mean))
        assert row.training_count == (5 if row.group == "old" else 2)
        assert (row.active_label == row.original_label) == (row.group == "old")
    first_label = classes.iloc[0].original_label
    original_vectors = frozen["old_train"]["embeddings"][frozen["old_train"]["labels"] == first_label]
    normalized_vectors = original_vectors / np.linalg.norm(original_vectors, axis=1, keepdims=True)
    assert not np.allclose(raw[0], normalized_vectors.mean(axis=0))


def test_csv_joins_and_frozen_orders_ignore_v1_outcomes(loaded):
    runs, frozen = loaded
    golden_scores, *_ = build_frozen_scores(frozen, runs[0].manifest, runs[0].frame)
    golden_orders, ranks, _ = make_rankings(golden_scores)
    assert set(ranks.method) == set(METHODS)
    assert len(ranks) == len(METHODS) * len(golden_scores)
    outcomes = set()
    for run in runs:
        outcomes.add(tuple(run.frame.negative_flip))
        mutated = run.frame.drop(columns=["negative_flip", "updated_prediction", "updated_prediction_cwe", "category"])
        scores, *_ = build_frozen_scores(frozen, run.manifest, mutated)
        pd.testing.assert_frame_equal(golden_scores, scores)
        orders, _, _ = make_rankings(scores)
        for method in METHODS:
            np.testing.assert_array_equal(golden_orders[method], orders[method])
    assert len(outcomes) > 1


def test_ties_and_alternating_prefixes():
    ids = ["CVE-C", "CVE-B", "CVE-D", "CVE-A", "CVE-E"]
    scores = pd.DataFrame({"cve_id": ids, **{m: [0, 0, -1, 0, -2] for m in METHODS}})
    scores["softmax"] = [9, 6, 8, 9, 2]
    orders, ranks, traces = make_rankings(scores)
    assert [ids[i] for i in orders["rcm2"]] == ["CVE-A", "CVE-B", "CVE-C", "CVE-D", "CVE-E"]
    assert [ids[i] for i in orders["rcm2_softmax"][:3]] == ["CVE-A", "CVE-C", "CVE-B"]
    trace = traces.query("method == 'rcm2_softmax'")
    assert trace.source.tolist()[:3] == ["rcm", "softmax", "rcm"]
    assert trace.source_rank.tolist()[:3] == [1, 2, 2]
    assert trace.duplicates_skipped.tolist()[:3] == [0, 1, 0]
    for m in METHODS:
        assert ranks.loc[ranks.method == m].cve_id.nunique() == len(ids)
    assert alternating_order("abc", "abc")[0] == list("abc")
    assert alternating_order("a", "abcd")[0] == list("abcd")
    assert alternating_order("", "abc")[0] == list("abc")
    assert alternating_order("abcd", "a")[0] == list("abcd")
    assert alternating_order([], []) == ([], [])


def test_cumulative_counts_and_full_cohort_subtype_results(loaded):
    runs, frozen = loaded
    run = runs[0]
    scores, *_ = build_frozen_scores(frozen, run.manifest, run.frame)
    orders, _, _ = make_rankings(scores)
    results = evaluate_run(run, scores, orders, [0, 5, 51, 100])
    curves = results["discovery_curves"]
    n = len(scores)
    for method, order in orders.items():
        curve = curves.loc[curves.method == method]
        np.testing.assert_array_equal(curve.tests_selected, np.arange(n + 1))
        np.testing.assert_allclose(curve.actual_budget_pct, 100 * np.arange(n + 1) / n)
        full_outcomes = run.frame.loc[scores.index[order]].category.to_numpy()
        for k in [0, 1, 2, 21, n]:
            old = (full_outcomes[:k] == "old_to_old").sum()
            incoming = (full_outcomes[:k] == "old_to_incoming").sum()
            assert tuple(curve.iloc[k][["old_to_old_found", "old_to_incoming_found", "regressions_found"]]) == (old, incoming, old + incoming)
    assert set(curves.loc[curves.tests_selected == n].regressions_found) == {run.frame.negative_flip.sum()}
    assert results["named_budgets"].groupby("budget_pct").tests_selected.first().tolist() == [0, 2, 21, n]
    cwe = results["per_cwe"]
    assert set(cwe.cwe_id) == set(run.manifest["old_cwes"])
    assert (cwe.groupby(["method", "budget_pct"]).cwe_tests_selected.sum().sort_index() ==
            results["named_budgets"].set_index(["method", "budget_pct"]).tests_selected.sort_index()).all()
    comparisons = results["comparisons"]
    assert (comparisons.additional_regressions == comparisons.gained - comparisons.lost).all()
    final = comparisons.loc[comparisons.budget_pct == 100]
    assert (final.overlap == n).all()
    assert (final.additional_regressions == 0).all()
    assert budget_size(10324, 5) == 517


def test_paired_selection_reports_each_event():
    masks = paired_selection(np.array([True, False, True, True]), np.array([False, True, False, True]),
                             np.array(["old_to_old", "old_to_incoming", "still_correct", "old_to_incoming"]))
    assert masks["gained"].tolist() == [True, False, False, False]
    assert masks["lost"].tolist() == [False, True, False, False]
    assert masks["new_nonregressing"].tolist() == [False, False, True, False]
    assert masks["overlap"].tolist() == [False, False, False, True]


def test_zero_metrics_random_and_curve_summaries():
    empty = discovery_curve([])
    assert empty.tests_selected.tolist() == [0]
    assert empty.actual_budget_pct.tolist() == [0]
    assert np.isnan(empty.selection_precision.iat[0])
    assert np.isnan(summarize_curve(empty)["budget_pct_for_80pct_recall"])
    none = discovery_curve(["still_correct"] * 3)
    assert none.regression_recall.isna().all()
    assert none.selection_precision.iloc[1:].eq(0).all()
    assert random_reference(none).regression_recall.isna().all()
    assert np.isnan(summarize_curve(none)["discovery_auc"])
    some = discovery_curve(["old_to_old", "still_correct", "old_to_old", "still_correct"])
    assert some.old_to_incoming_recall.isna().all()
    assert some.regression_recall.tolist() == [0, 0.5, 0.5, 1, 1]
    np.testing.assert_allclose(random_reference(some).regressions_found, [0, .5, 1, 1.5, 2])
    np.testing.assert_allclose(random_reference(some).regression_recall, [0, .25, .5, .75, 1])
    assert summarize_curve(some) == dict(discovery_auc=0.625, tests_for_80pct_recall=3, budget_pct_for_80pct_recall=75.0)
    seeds = pd.DataFrame(dict(strategy=["replay"] * 3, paired_pp=[-3.0, 3.0, np.nan]))
    summary = seed_summary(seeds, ["strategy"], ["paired_pp"]).iloc[0]
    assert summary.defined_runs == 2 and summary["mean"] == 0 and summary.sample_sd == pytest.approx(np.sqrt(18))


def test_zero_regression_and_zero_test_budget_tables_preserve_classes(loaded):
    runs, frozen = loaded
    run = runs[0]
    scores, *_ = build_frozen_scores(frozen, run.manifest, run.frame)
    no_flips = replace(run, frame=run.frame.assign(category="still_correct"))
    for cohort in (scores, scores.iloc[:0]):
        orders, _, _ = make_rankings(cohort)
        tables = evaluate_run(no_flips, cohort, orders, [0, 5, 100])
        assert tables["named_budgets"].regression_recall.isna().all()
        assert tables["per_cwe"].old_to_old_recall.isna().all()
        assert tables["per_cwe"].cwe_id.nunique() == len(run.manifest["old_cwes"])
        assert tables["comparisons"].additional_regressions.eq(0).all()
        assert tables["comparisons"].recall_difference_pp.isna().all()
        assert tables["comparisons"].loc[lambda t: t.tests_selected == 0].selected_set_jaccard.isna().all()


@pytest.mark.parametrize("defect, message", [
    ("smoke", "Smoke/integration artifacts rejected"),
    ("ambiguous", "Ambiguous runs"),
    ("incompatible", "Incompatible cohort"),
    ("missing_run", "old_test_regressions.csv"),
    ("missing_root_input", "resolved_paths.json"),
    ("missing_cache", "arrays.npz"),
    ("checksum", "Completion checksum mismatch"),
])
def test_rejects_invalid_artifacts_with_incomplete_status(saved, defect, message):
    directory = sorted((saved / "runs").iterdir())[0]
    changes = directory / "old_test_regressions.csv"
    if defect == "ambiguous":
        shutil.copytree(directory, directory.with_name(directory.name + "-duplicate"))
    elif defect == "incompatible":
        frame = pd.read_csv(changes)
        frame.loc[0, "softmax_margin_risk"] += .005
        frame.to_csv(changes, index=False)
        complete = read_json(directory / "complete.json")
        complete["artifacts"][changes.name] = file_hash(changes)
        write_json(directory / "complete.json", complete)
    elif defect == "missing_run":
        changes.unlink()
    elif defect == "missing_root_input":
        (saved / "resolved_paths.json").unlink()
    elif defect == "missing_cache":
        score_identity = read_json(directory / "metrics.json")["score_identity"]
        frozen = read_json(saved / "cache" / score_identity / "metadata.json")["key"]["frozen"]
        (saved / "cache" / frozen["old_test"] / "arrays.npz").unlink()
    elif defect == "checksum":
        changes.write_text(changes.read_text() + "\n")
    with pytest.raises(ValueError, match=message):
        analyze(VariantConfig(str(saved), allow_synthetic_fixture=defect != "smoke"))
    status = read_json(saved / "diagnostics" / OUTPUT_NAME / "validation.json")
    assert status["status"] == "incomplete"
    assert message in status["error"]
    if defect in {"ambiguous", "missing_run"}:
        assert (saved / "diagnostics" / OUTPUT_NAME / "discovered_runs.csv").is_file()


def test_end_to_end_artifact_only(saved, monkeypatch):
    real_import = builtins.__import__

    def guard(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "transformers"} or name in {"rcm.experiments.suite", "rcm.experiments.training"}:
            pytest.fail(f"Unexpected model, training, or suite import: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guard)
    before = {p: file_hash(p) for p in saved.rglob("*") if p.is_file()}
    status = analyze(VariantConfig(str(saved), allow_synthetic_fixture=True))
    output = saved / "diagnostics" / OUTPUT_NAME
    assert status["status"] == "complete"
    assert status["method_run_evaluations"] == 72
    assert status["eligible_tests"] == 40
    assert status["primary_tests_selected"] == 2
    assert all(file_hash(path) == checksum for path, checksum in before.items())
    assert all(p in before or p.is_relative_to(output) for p in saved.rglob("*") if p.is_file())
    assert "description" not in (output / "source_artifacts.json").read_text()
    assert len(list(output.glob("*.png"))) == len(list(output.glob("*.html"))) == 8
    assert all("Plotly.newPlot" in p.read_text() for p in output.glob("*.html"))
    curves = pd.read_csv(output / "discovery_curves.csv.gz")
    assert len(curves) == 72 * (40 + 1)
    assert len(pd.read_csv(output / "named_budgets.csv")) == 72 * 9
    assert len(pd.read_csv(output / "comparisons.csv")) == 7 * 9 * 9
    assert "Synthetic fixture demonstration" in (output / "findings.md").read_text()


def test_new_notebook_is_valid_and_uses_the_implementation_ref():
    path = Path("notebooks/compare_rcm_variants_colab.ipynb")
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
    source = "\n".join(cell.source for cell in nb.cells)
    assert 'REPO_REF = "codex/compare-rcm-variants"' in source
    assert "variant_pipeline import VariantConfig, analyze" in source
    assert "requirements-analysis.txt" in source
    assert "sys.executable" in source
    assert "run_experiments" not in source
