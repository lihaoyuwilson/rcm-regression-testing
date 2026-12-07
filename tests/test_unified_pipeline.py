"""Tests for the unified pipeline (rcm.pipeline): methods, metrics, run plan, evaluation, reports."""
import copy
import csv
import json
import math

import numpy as np
import pytest

from rcm.pipeline import config, methods
from rcm.pipeline.metrics import ranking_metrics

CFG = config.load()

FIELDS = ["cve_id", "true_label", "old_prediction", "old_correct", "rcm", "softmax_margin_risk",
          "incoming_similarity", "old_margin", "predicted_culprit", "updated_prediction", "negative_flip"]


# ----- methods
def test_method_names_are_readable():
    assert methods.NAMES["hybrid_rcm_softmax"] == "Hybrid: RCM + Softmax"
    assert methods.NAMES["hybrid_extended_softmax"] == "Hybrid: Extended RCM + Softmax"
    assert not any(name.startswith("rcm2") or name.startswith("rcm3") for name in methods.METHODS)


def test_stable_order_breaks_ties_by_cve_id():
    order = methods.stable_order(np.array([1.0, 2.0, 1.0]), ["CVE-c", "CVE-b", "CVE-a"])
    assert list(order) == [1, 2, 0]


def test_alternate_starts_with_first_and_skips_duplicates():
    assert list(methods.alternate([0, 1, 2, 3], [3, 0, 2, 1])) == [0, 3, 1, 2]


def test_method_scores_cover_every_method_with_old_margin():
    ids = [f"CVE-{i}" for i in range(6)]
    rcm = [0.1, 0.9, 0.3, 0.4, 0.2, 0.8]
    soft = [0.9, 0.1, 0.2, 0.8, 0.3, 0.4]
    margin = [0.5, -1, -1, -1, -1, -1]
    scores = methods.method_scores(ids, rcm, soft, [0] * 6, margin)
    assert list(scores) == list(methods.METHODS)
    rank = lambda s: list(methods.stable_order(np.asarray(s), ids))
    assert rank(scores["rcm"])[0] == 1
    assert rank(scores["rcm_extended"])[0] == 1          # max(A-B, C-B): 0.9 still the top
    hybrid = rank(scores["hybrid_rcm_softmax"])
    assert hybrid[:2] == [1, 0]                           # RCM top, then Softmax top
    without = methods.method_scores(ids, rcm, soft, [0] * 6)
    assert "rcm_extended" not in without and "hybrid_extended_softmax" not in without


# ----- metrics (APFD cases kept from the RQ2 script's tests)
IDS4 = ["CVE-1", "CVE-2", "CVE-3", "CVE-4"]


def test_apfd_early_and_late_detection():
    early = ranking_metrics([1, 0, 0, 0], [4, 3, 2, 1], IDS4)
    late = ranking_metrics([1, 0, 0, 0], [1, 2, 3, 4], IDS4)
    assert early["apfd"] == pytest.approx(0.875)
    assert late["apfd"] == pytest.approx(0.125)


def test_budget_rounding_and_80pct_recall():
    ids = [f"CVE-{i}" for i in range(5)]
    m = ranking_metrics([1, 0, 1, 0, 0], [5, 4, 3, 2, 1], ids)
    assert m["recall_at_1pct"] == pytest.approx(0.5)      # ceil(5 * 1%) = 1 test
    assert m["tests_for_80pct_recall"] == 3
    assert m["budget_for_80pct_recall"] == pytest.approx(0.6)


def test_perfect_and_reverse_ranking():
    perfect = ranking_metrics([1, 1, 0, 0], [4, 3, 2, 1], IDS4)
    reverse = ranking_metrics([1, 1, 0, 0], [1, 2, 3, 4], IDS4)
    assert perfect["auroc"] == 1.0 and perfect["average_precision"] == 1.0
    assert reverse["auroc"] == 0.0


def test_no_flips_is_an_error():
    with pytest.raises(ValueError):
        ranking_metrics([0, 0, 0], [1, 2, 3], ["a", "b", "c"])


# ----- plan
def test_plan_lists_fourteen_runs_with_existing_folder_names():
    runs = config.plan(CFG)
    names = {str(r.directory) for r in runs}
    assert len(runs) == 14
    assert {"outputs/update_seed0", "outputs/update_seed21", "outputs/update_seed42",
            "outputs/update_seed42_replay_2p5pct", "outputs/incoming_3_subsetseed42_1/update",
            "outputs/update_seed42_full_data", "outputs/update_seed42_fresh"} <= names
    base = next(r for r in runs if str(r.directory) == "outputs/update_seed42")
    assert set(base.factors) == {"seed", "replay_fraction", "incoming", "strategy"}
    assert all(r.seed == 42 for r in runs if r.factors != ("seed",))


def test_incoming_subset_matches_three_class_point():
    manifest = {"incoming_cwes": [f"CWE-{i}" for i in range(22)]}
    a = config.incoming_subset(manifest, 3, 42)
    assert a == config.incoming_subset(manifest, 3, 42) and len(a) == 3
    assert config.incoming_subset(manifest, 22, 42) == manifest["incoming_cwes"]


# ----- evaluation and reports on fake runs
def fake_run(path, seed, shift=0, margin=True):
    rng = np.random.default_rng(seed * 100 + shift)
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(80):
        true = i % 5
        old = true if i % 6 else (true + 1) % 5
        risk = rng.random()
        flipped = old == true and risk > 0.7
        culprit = 5 + i % 3
        rows.append({"cve_id": f"CVE-{i:03d}", "true_label": true, "old_prediction": old,
                     "old_correct": int(old == true), "rcm": risk + rng.normal(0, .1),
                     "softmax_margin_risk": risk + rng.normal(0, .3), "incoming_similarity": rng.random(),
                     "old_margin": rng.normal() if margin else "",
                     "predicted_culprit": culprit,
                     "updated_prediction": (culprit if i % 4 else (true + 1) % 5) if flipped else true,
                     "negative_flip": int(flipped)})
    fields = FIELDS if margin else [f for f in FIELDS if f != "old_margin"]
    with (path / "old_test_regressions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (path / "summary.json").write_text(json.dumps({"updated_old_accuracy": .8, "updated_new_accuracy": .7}))


@pytest.fixture
def finished(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    pytest.importorskip("scipy")
    monkeypatch.chdir(tmp_path)
    cfg = copy.deepcopy(CFG)
    for i, run in enumerate(config.plan(cfg)):
        fake_run(run.directory, run.seed, shift=i)
    return cfg


def test_evaluate_all_writes_every_method(finished):
    from rcm.pipeline import evaluate
    results = evaluate.evaluate_all(finished)
    assert len(results) == 14
    with (config.plan(finished)[0].directory / "rankings.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["method"] for r in rows] == list(methods.METHODS)
    assert all(0 <= float(r["apfd"]) <= 1 for r in rows)


def test_evaluate_rejects_inconsistent_flips(finished):
    from rcm.pipeline import evaluate
    path = config.plan(finished)[0].directory / "old_test_regressions.csv"
    rows = list(csv.DictReader(path.open()))
    rows[1]["negative_flip"] = str(1 - int(rows[1]["negative_flip"]))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="disagree"):
        evaluate.load_run(path.parent)


def test_rq3_and_robustness_reports(finished):
    from rcm.pipeline import evaluate, rq3
    results = evaluate.evaluate_all(finished)
    rq3.run(finished, results)
    out = config.Path(finished["results"])
    for factor, n in (("replay_fraction", 4), ("incoming", 7), ("strategy", 3)):
        summary = list(csv.DictReader((out / "rq3" / f"{factor}_summary.csv").open()))
        assert len({r[factor] for r in summary}) == n
        assert (out / "rq3" / f"{factor}.png").is_file()
    corr = json.loads((out / "rq3" / "incoming_change_correlation.json").read_text())
    assert corr["runs"] == 7 and not math.isnan(corr["tau_b"])
    rows = list(csv.DictReader((out / "rq3" / "robustness" / "summary.csv").open()))
    assert {r["runs"] for r in rows} == {"14"}
    text = (out / "rq3" / "README.md").read_text()
    assert "## Robustness" in text and "## Uncertainty: paired bootstrap" in text
    ci = list(csv.DictReader((out / "rq3" / "bootstrap_ci.csv").open()))
    assert len(ci) == 14 * 3
    assert all(float(r["recall_at_5pct_ci_lower"]) <= float(r["recall_at_5pct_ci_upper"]) for r in ci)


def test_cli_plan_runs_without_data(tmp_path, monkeypatch, capsys):
    from rcm.pipeline.__main__ import main
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "experiments.json").write_text(json.dumps(CFG))
    main(["plan"])
    assert capsys.readouterr().out.count("to run") == 14


def test_manual_review_summary_matches_saved_table():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    from rcm.pipeline.rq2 import REVIEW, review_summary
    saved = pd.read_csv("results/ariful_seed42/followup/rq2_review_summary.csv")
    pd.testing.assert_frame_equal(review_summary(pd.read_csv(REVIEW)), saved, check_dtype=False)


def test_rq1_report_on_fake_runs(finished):
    from rcm.pipeline import evaluate, rq1
    manifest = {"old_class_count": 5, "old_cwes": [f"CWE-{i}" for i in range(5)], "incoming_cwes": [f"CWE-{i}" for i in range(5, 8)],
                "label_to_id": {f"CWE-{i}": i for i in range(8)}}
    prepared = config.Path(finished["data"]["prepared_dir"])
    prepared.mkdir(parents=True)
    (prepared / "manifest.json").write_text(json.dumps(manifest))
    rq1.run(finished, evaluate.evaluate_all(finished), supplementary=False)
    out = config.Path(finished["results"]) / "rq1"
    rows = list(csv.DictReader((out / "seed42_rankings.csv").open()))
    assert [r["name"] for r in rows] == list(methods.NAMES.values())
    seeds = list(csv.DictReader((out / "seeds_summary.csv").open()))
    assert seeds and "0, 21, 42" in {r["all_seeds"] for r in seeds}
    assert (out / "seed42_discovery_curves.png").is_file()


def test_rq2_readme_from_saved_tables(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    import shutil
    from rcm.pipeline.rq2 import write_readme
    src = config.Path("results/ariful_seed42")
    for f in [*src.glob("*.csv"), src / "analysis_metadata.json", src / "followup" / "rq2_class_chance_summary.csv"]:
        shutil.copy(f, tmp_path)
    shutil.copy(src / "followup" / "rq2_review_summary.csv", tmp_path / "review_summary.csv")
    write_readme(tmp_path)
    text = (tmp_path / "README.md").read_text()
    assert "**46.9%**" in text and "**10/25 (40.0%)**" in text and "| Overall | 30 | 2 |" in text


def test_rq1_supplementary_section(tmp_path):
    from rcm.pipeline.rq1 import supplementary_section
    sup = tmp_path / "supplementary"
    (sup / "budget").mkdir(parents=True)
    (sup / "budget" / "budget_checkpoints.csv").write_text(
        "budget_pct,tests_run,rcm_recall,softmax_margin_risk_recall,incoming_similarity_recall,random_recall\n"
        "5,517,0.442,0.363,0.24,0.05\n")
    (sup / "ablation").mkdir()
    (sup / "ablation" / "ablation_comparison.csv").write_text(
        "condition,negative_flips,delta_recall_at_5pct,delta_auroc,delta_recall_at_5pct_ci_lower,"
        "delta_recall_at_5pct_ci_upper,delta_auroc_ci_lower,delta_auroc_ci_upper\n"
        "all_classes,867,0.078,-0.07,0.049,0.104,-0.08,-0.06\n")
    (sup / "diagnosis").mkdir()
    (sup / "diagnosis" / "diagnosis_summary.json").write_text(json.dumps({"destination_evaluation": {
        "n_incoming_destination_flips": 775, "k": 3, "rcm_top1_accuracy": .494, "rcm_topk_accuracy": .766,
        "training_frequency_top1_accuracy": .166, "training_frequency_topk_accuracy": .357,
        "uniform_random_expected_top1": 1 / 22, "uniform_random_expected_topk": 3 / 22}}))
    text = "\n".join(supplementary_section(tmp_path))
    assert "| 5% | 517 | 44.2% | 36.3%" in text
    assert "+7.8 pp [+4.9, +10.4]" in text
    assert "**49.4%** | **76.6%**" in text


def test_bootstrap_point_estimates_match_metrics():
    from rcm.pipeline.uncertainty import paired_bootstrap
    rng = np.random.default_rng(3)
    n = 2000
    ids = [f"CVE-{i:05d}" for i in range(n)]
    y = (rng.random(n) < 0.1).astype(int)
    scores = methods.method_scores(ids, rng.random(n) + y * .4, rng.random(n) + y * .6, rng.random(n), rng.random(n))
    rows = paired_bootstrap(dict(flips=y, ids=ids, scores=scores), replicates=200)
    row = next(r for r in rows if r["comparison"] == "RCM minus Softmax margin")
    a, b = (ranking_metrics(y, scores[m], ids) for m in ("rcm", "softmax_margin"))
    assert row["auroc"] == pytest.approx(a["auroc"] - b["auroc"])
    assert row["recall_at_5pct"] == pytest.approx(a["recall_at_5pct"] - b["recall_at_5pct"])
    assert row["auroc_ci_lower"] < row["auroc"] < row["auroc_ci_upper"]


def test_summary_explains_metrics(tmp_path, monkeypatch):
    from rcm.pipeline import report
    monkeypatch.chdir(tmp_path)
    report.run({"results": "results"})
    text = (tmp_path / "results" / "SUMMARY.md").read_text()
    for term in ("Recall@k%", "APFD", "AUROC", "Average precision", "bootstrap", "Permutation p", "Negative flip"):
        assert term in text
