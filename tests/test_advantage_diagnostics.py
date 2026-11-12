"""CPU-only saved-artifact tests. No experiment runner/model training calls."""
from copy import deepcopy
import json
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

from rcm.diagnostics.artifacts import (discover_runs, read_examples, validate_cohort, resolve_embeddings, load_cache)
from rcm.diagnostics.analysis import (rank_cohort, budget_size, detection_tables, shared_projection,
                                      replay_transitions, strategy_change_table, seed_summary)
from rcm.diagnostics.fixture import create_saved_fixture
from rcm.diagnostics.pipeline import AnalysisConfig, analyze
from rcm.experiments.artifacts import read_json, write_json, digest, file_hash


@pytest.fixture
def saved(tmp_path):
    return create_saved_fixture(tmp_path / "saved")


def load_runs(root):
    runs, _ = discover_runs(root, allow_integration=True)
    validate_cohort(runs, read_json(root / "v0_identity.json"))
    return runs


def refresh_marker(directory, name):
    marker = read_json(directory / "complete.json")
    marker["artifacts"][name] = file_hash(directory / name)
    write_json(directory / "complete.json", marker)


def test_shuffled_join_and_fixed_ranks(saved):
    runs = load_runs(saved)
    ranked, _, _, _ = detection_tables(runs)
    first = next(iter(ranked.values()))
    cols = ["rcm_rank", "softmax_rank", "rcm_percentile", "softmax_percentile"]
    for df in ranked.values():
        pd.testing.assert_frame_equal(first[cols], df[cols])
    transitions = replay_transitions(ranked)
    for row in transitions.itertuples():
        for strategy in ("full_data_continuation", "fresh_training"):
            actual = ranked[strategy, row.seed].loc[row.cve_id]
            assert getattr(row, strategy + "_category") == actual.category


def test_stable_ties_and_ceiling():
    frame = pd.DataFrame(dict(cve_id=["b", "a", "c"], eligible=[1, 1, 0], rcm=[1., 1., 3.], softmax_margin_risk=[2., 2., 4.])).set_index("cve_id", drop=False)
    ranked, k = rank_cohort(frame, 5)
    assert k == 1 and ranked.loc["a", "rcm_rank"] == 1
    assert ranked.loc["b", "rcm_rank"] == 2 and "c" not in ranked.index
    assert budget_size(10324, 5) == 517
    assert budget_size(21, 5) == 2
    assert budget_size(0, 5) == 0
    with pytest.raises(ValueError):
        budget_size(1, 0)


def test_full_cohort_selection_before_subtypes(saved):
    run = load_runs(saved)[0]
    df = run.frame.copy()
    df["eligible"] = 1
    df["negative_flip"] = 0
    df["category"] = "still_correct"
    ids = df.cve_id.tolist()
    df["rcm"] = np.arange(len(df), 0, -1)
    df["softmax_margin_risk"] = df.rcm
    df.loc[ids[-1], ["negative_flip", "category"]] = [1, "old_to_incoming"]
    run.frame = df
    _, overall, subtype, _ = detection_tables([run])
    incoming = subtype.loc[subtype.subtype == "old_to_incoming"]
    assert incoming.total_regressions.tolist() == [1, 1]
    assert incoming.regressions_found.tolist() == [0, 0]
    assert overall.iloc[0].tests_selected == 3  # ceil(41*.05)


def test_regression_classification_uses_saved_cwe_sets(saved):
    run = load_runs(saved)[0]
    df = run.frame
    old = set(run.manifest["old_cwes"])
    assert (df.loc[(df.eligible == 1) & (df.updated_prediction_cwe == df.cwe_id), "category"] == "still_correct").all()
    assert df.loc[df.category == "old_to_old", "updated_prediction_cwe"].isin(old).all()
    assert df.loc[df.category == "old_to_incoming", "updated_prediction_cwe"].isin(run.manifest["incoming_cwes"]).all()
    assert (df.loc[df.eligible == 0, "category"] == "ineligible").all()
    # Original incoming IDs deliberately differ from active classifier IDs.
    assert run.manifest["active_to_original"]["3"] != 3


def test_recall_decomposition_products_and_seed_summary(saved):
    _, overall, subtypes, parts = detection_tables(load_runs(saved))
    for row in overall.itertuples():
        delta = parts.loc[(parts.strategy == row.strategy) & (parts.seed == row.seed)]
        assert row.recall_difference_pp == pytest.approx(delta.weighted_difference_pp.sum())
        assert row.decomposition_residual_pp == pytest.approx(0)
    changes = strategy_change_table(parts)
    assert np.allclose(changes.advantage_change_pp, changes.mixture_effect_pp + changes.within_type_effect_pp)
    # This fixture has a changing mixture and within-type gaps. Check mean of
    # products, never product of separate means.
    summary = seed_summary(parts, ["strategy", "subtype"], ["weighted_difference_pp"])
    for row in summary.itertuples():
        actual = parts.loc[(parts.strategy == row.strategy) & (parts.subtype == row.subtype), "weighted_difference_pp"]
        assert row.weighted_difference_pp_mean == pytest.approx(actual.mean())
        assert row.weighted_difference_pp_std == pytest.approx(actual.std(ddof=1))


def test_zero_subtype_and_zero_regression_denominators(saved):
    run = load_runs(saved)[0]
    df = run.frame
    df.loc[df.eligible == 1, "category"] = "still_correct"
    df["negative_flip"] = 0
    _, overall, subtypes, parts = detection_tables([run])
    assert overall.rcm_recall.isna().all() and subtypes.subtype_recall.isna().all()
    assert parts.weighted_difference_pp.isna().all()
    eligible_id = df.loc[df.eligible == 1].index[0]
    df.loc[eligible_id, ["negative_flip", "category"]] = [1, "old_to_old"]
    _, overall, subtypes, parts = detection_tables([run])
    zero = subtypes.loc[subtypes.subtype == "old_to_incoming"]
    assert zero.subtype_recall.isna().all() and (zero.subtype_share == 0).all()
    assert parts.loc[parts.subtype == "old_to_incoming", "weighted_difference_pp"].iloc[0] == 0
    assert overall.decomposition_residual_pp.iloc[0] == pytest.approx(0)


def test_content_addressed_cache_resolution_and_selected_centroids(saved):
    run = load_runs(saved)[0]
    frozen, metadata = resolve_embeddings(saved, run, read_json(saved / "v0_identity.json"))
    assert metadata["score"]["identity"] == run.metrics["score_identity"]
    assert len(frozen["selected_incoming"]["ids"]) == 44
    assert len(frozen["incoming_train"]["ids"]) == 69
    assert frozen["selected_incoming"]["labels"].min() > 1000
    ranked, _ = rank_cohort(run.frame)
    coords, centers, settings = shared_projection(frozen, run.manifest, ranked.index, expected_frame=run.frame)
    assert len(coords) == len(ranked) and len(centers) == 25
    assert len(settings["training_ids"]) == 59


def test_fixed_projection_and_no_test_fit(saved):
    runs = load_runs(saved)
    first = runs[0]
    frozen, _ = resolve_embeddings(saved, first, read_json(saved / "v0_identity.json"))
    eligible = first.frame.loc[first.frame.eligible == 1].index
    coords, centers, settings = shared_projection(frozen, first.manifest, eligible)
    for run in runs[1:]:
        other, other_centers, other_settings = shared_projection(frozen, run.manifest, run.frame.loc[run.frame.eligible == 1].index[::-1])
        pd.testing.assert_frame_equal(coords, other)
        pd.testing.assert_frame_equal(centers, other_centers)
        assert settings == other_settings
    changed = deepcopy(frozen)
    changed["old_test"]["embeddings"] *= 3
    # Normalization removes magnitude; test embeddings never enter fitting.
    other, _, other_settings = shared_projection(changed, first.manifest, eligible)
    assert np.allclose(other[["x", "y"]], coords[["x", "y"]])
    assert other_settings["components"] == settings["components"]


@pytest.mark.parametrize("field", ["rcm", "true_label", "old_prediction", "negative_flip", "predicted_culprit_cwe"])
def test_incompatible_rows_rejected(saved, field):
    runs = load_runs(saved)
    run = runs[1]
    path = run.directory / "old_test_regressions.csv"
    df = pd.read_csv(path)
    df.loc[0, field] = "CWE-invalid" if field == "predicted_culprit_cwe" else df.loc[0, field] + 1
    df.to_csv(path, index=False)
    with pytest.raises(ValueError):
        read_examples(run)


def test_duplicate_ids_rejected(saved):
    run = load_runs(saved)[0]
    path = run.directory / "old_test_regressions.csv"
    df = pd.read_csv(path)
    df.loc[1, "cve_id"] = df.loc[0, "cve_id"]
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Unique"):
        read_examples(run)


def test_smoke_rejected_by_default(saved):
    with pytest.raises(ValueError, match="Smoke/integration"):
        discover_runs(saved)


def test_ambiguous_selection_requires_explicit_override(saved):
    run = load_runs(saved)[0]
    duplicate = run.directory.with_name(run.directory.name + "-other")
    shutil.copytree(run.directory, duplicate)
    with pytest.raises(ValueError, match="Ambiguous"):
        discover_runs(saved, allow_integration=True)
    runs, _ = discover_runs(saved, overrides={f"{run.strategy}:{run.seed}": run.directory.name}, allow_integration=True)
    assert len(runs) == 9 and duplicate not in [r.directory for r in runs]


def test_cache_checksum_and_wrong_identity_rejected(saved):
    run = load_runs(saved)[0]
    identity = run.metrics["score_identity"]
    path = saved / "cache" / identity / "arrays.npz"
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        resolve_embeddings(saved, run, read_json(saved / "v0_identity.json"))
    with pytest.raises(ValueError, match="Invalid cache identity"):
        load_cache(saved, "../escape", "old_test")


def test_incompatible_provenance_rejected(saved):
    runs = load_runs(saved)
    runs[1].identity = deepcopy(runs[1].identity)
    runs[1].config["context"]["scoring_max_length"] += 1
    with pytest.raises(ValueError, match="scoring_max_length"):
        validate_cohort(runs, read_json(saved / "v0_identity.json"))


def test_complete_artifact_only_demo_and_missing_cache_preserves_figures(saved, monkeypatch):
    # Any accidental inference/training import or compute-cache helper call fails.
    from rcm.experiments import cache
    def forbidden(*a, **k):
        raise AssertionError("Cache recreation is forbidden")
    monkeypatch.setattr(cache, "array_cache", forbidden)
    for module in ("torch", "transformers", "rcm.experiments.suite", "rcm.experiments.training"):
        monkeypatch.setitem(sys.modules, module, None)
    originals = {p: file_hash(p) for p in saved.rglob("*") if p.is_file()}
    result = analyze(AnalysisConfig(str(saved), allow_integration=True))
    assert result["status"] == "complete"
    out = saved / "diagnostics/rcm_advantage_c22"
    assert len(list(out.glob("*.html"))) == 3
    assert len(list(out.glob("*.png"))) == 7
    for p in out.glob("*.html"):
        assert "plotly.js" in p.read_text() and p.stat().st_size > 1_000_000
    assert all(file_hash(p) == h for p, h in originals.items())
    assert read_json(out / "source_artifacts.json")["analysis_source_sha256"]
    run = load_runs(saved)[0]
    meta = read_json(saved / "cache" / run.metrics["score_identity"] / "metadata.json")
    missing = saved / "cache" / meta["key"]["frozen"]["old_test"] / "arrays.npz"
    missing.unlink()
    result = analyze(AnalysisConfig(str(saved), allow_integration=True))
    assert result["status"] == "partial"
    assert (out / "rank_comparison.html").exists() and (out / "detection_by_type.png").exists()
    assert not (out / "projection_coordinates.csv").exists()
    assert "unavailable" in (out / "frozen_embedding_map.html").read_text()
    assert any(not row["available"] and row["path"] == str(missing) for row in read_json(out / "artifact_availability.json"))
    assert not missing.exists()


def test_notebook_valid_secure_and_separate():
    import nbformat
    notebook = nbformat.read("notebooks/inspect_rcm_advantage_colab.ipynb", as_version=4)
    nbformat.validate(notebook)
    code = "\n".join(c.source for c in notebook.cells if c.cell_type == "code")
    for i, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"analysis_cell_{i}", "exec")
            assert cell.outputs == []
    assert 'OUTPUT_NAME = "rcm-all-bf16-b32-v1"' in code
    assert "ALLOW_INFERENCE_FALLBACK = False" in code
    assert "scripts.run_experiments" not in code
    assert "codex/controlled-experiment-suite" not in code
    assert 'REPO_REF = "codex/inspect-rcm-advantage"' in code
    assert "http.https://github.com/.extraheader" in code


def test_missing_identity_uses_saved_status_path(saved):
    run = load_runs(saved)[0]
    (run.directory / "identity.json").unlink()
    runs, table = discover_runs(saved, allow_integration=True)
    row = table.loc[(table.strategy == run.strategy) & (table.seed == run.seed)].iloc[0]
    assert row.status == "missing" and row.directory == str(run.directory)
    assert len(runs) == 8


def test_integration_run_rejected_even_if_root_not_smoke(saved):
    write_json(saved / "resolved_config.json", dict(smoke=False))
    with pytest.raises(ValueError, match="Integration-check"):
        discover_runs(saved)


def test_frozen_cache_provenance_mismatch_rejected(saved):
    run = load_runs(saved)[0]
    wrong_v0 = read_json(saved / "v0_identity.json")
    wrong_v0["identity"]["sha256"] = digest("different checkpoint")
    with pytest.raises(ValueError, match="checkpoint"):
        resolve_embeddings(saved, run, wrong_v0)
