"""CPU controls, actual tiny-BERT initialization, recovery and suite integration."""
from __future__ import annotations

import csv
from pathlib import Path
from copy import deepcopy

import numpy as np
import pytest

from rcm.data import prepare_cve_splits
from rcm.experiments.artifacts import (claim, digest, is_complete, mark_complete, read_json, write_json)
from rcm.experiments.cache import array_cache, subset_scores
from rcm.experiments.config import count_specs, plan_conditions, resolve_config, training_settings
from rcm.experiments.data import active_subset, fixed_replay, incoming_order, load_prepared
from rcm.experiments.metrics import bootstrap, evaluate_run, method_metrics, paired_ranking, stable_order


@pytest.fixture
def prepared(tmp_path):
    source = tmp_path / "source.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cve_id", "description", "cwe_id"])
        for c in range(10):
            for n in range(20):
                writer.writerow([f"c{c:02d}-{n:02d}", f"class {c} sample {n}", f"CWE-{100+c}"])
    path = tmp_path / "prepared"
    prepare_cve_splits(source, path, old_count=2, new_count=8)
    return load_prepared(path)


def test_percentages_and_pool_validation():
    assert count_specs(25, 22) == [
        dict(incoming_count=3, requested_percentage=10, actual_percentage=12),
        dict(incoming_count=5, requested_percentage=20, actual_percentage=20),
        dict(incoming_count=8, requested_percentage=30, actual_percentage=32)]
    assert count_specs(25, 22, counts=[22])[0]["actual_percentage"] == 88
    assert count_specs(25, 22, percentages=[2])[0]["incoming_count"] == 1
    for counts in ([0], [23], [1.5]):
        with pytest.raises(ValueError):
            count_specs(25, 22, counts=counts)
    with pytest.raises(ValueError):
        count_specs(25, 22, percentages=[1])


def test_nested_order_and_fixed_old_cohorts(prepared):
    manifest, splits, fingerprints = prepared
    untouched = deepcopy(splits)
    prior = set()
    for count in (3, 5, 8):
        subset, meta = active_subset(manifest, splits, count)
        assert prior <= set(meta["incoming_cwes"])
        assert meta["incoming_cwes"] == manifest["incoming_cwes"][:count]
        prior = set(meta["incoming_cwes"])
        for split in ("train", "val", "test"):
            assert [r["cve_id"] for r in subset[split]["old"]] == [r["cve_id"] for r in splits[split]["old"]]
            assert {r["cwe_id"] for r in subset[split]["new"]} == prior
    assert splits == untouched
    assert incoming_order(manifest, 99) == incoming_order(manifest, 99)
    assert incoming_order(manifest, 99) != incoming_order(manifest)
    assert len(fingerprints) == 4


def test_active_remapping_retains_original_ids(prepared):
    manifest, splits, _ = prepared
    subset, meta = active_subset(manifest, splits, 3, subset_seed=99)
    assert list(meta["cwe_to_active_id"].values()) == list(range(5))
    for split in subset.values():
        for rows in split.values():
            for r in rows:
                assert meta["original_to_active"][str(r["original_label"])] == r["label"]
                assert meta["active_to_original"][str(r["label"])] == r["original_label"]
                if r["phase"] == "old":
                    assert r["label"] == r["original_label"]


def test_budget_even_no_replacement_and_test_unchanged(prepared):
    manifest, splits, _ = prepared
    natural, _ = active_subset(manifest, splits, 3)
    limited, meta = active_subset(manifest, splits, 3, train_budget=10, sample_seed=8)
    assert limited["val"] == natural["val"] and limited["test"] == natural["test"]
    rows = limited["train"]["new"]
    assert len(rows) == len({r["cve_id"] for r in rows}) == 10
    assert sorted(sum(r["cwe_id"] == c for r in rows) for c in meta["incoming_cwes"]) == [3, 3, 4]
    assert meta["control"] == "fixed_incoming_budget"
    assert limited == active_subset(manifest, splits, 3, train_budget=10, sample_seed=8)[0]
    for budget in (2, 1000):
        with pytest.raises(ValueError):
            active_subset(manifest, splits, 3, train_budget=budget)


def test_replay_reused_and_detects_changes(prepared, tmp_path):
    _, splits, _ = prepared
    path = tmp_path / "replay.json"
    rows = splits["train"]["old"]
    one = fixed_replay(rows, path, fraction=.05, seed=42)
    for update_seed in (43, 44, 45):
        assert fixed_replay(rows, path, fraction=.05, seed=42) == one
    assert sum(read_json(path)["class_coverage"].values()) == len(one)
    with pytest.raises(ValueError, match="Incompatible"):
        fixed_replay(rows, path, fraction=.05, seed=43)
    saved = read_json(path)
    saved["sample_ids"] = [rows[0]["cve_id"]] * len(one)
    write_json(path, saved)
    with pytest.raises(ValueError, match="corrupt"):
        fixed_replay(rows, path, fraction=.05, seed=42)


def test_profile_counts_dedup_and_reference_reuse():
    cfg = resolve_config({})
    assert len(plan_conditions(cfg, "training_comparison")) == 9
    assert len(plan_conditions(cfg, "class_sweep")) == 12  # 9 additions + missing reference
    all_conditions = plan_conditions(cfg, "all")
    assert len(all_conditions) == 18
    assert len(plan_conditions(cfg, "full_factorial")) == 36
    duplicate = resolve_config({"incoming_counts": [3, 3, 22], "update_seeds": [43, 43]})
    assert len(plan_conditions(duplicate, "all")) == 4
    assert len({(r["incoming_count"], r["strategy"], r["update_seed"]) for r in all_conditions}) == 18
    assert training_settings(cfg, "fresh_training")["epochs"] > training_settings(cfg, "replay_continuation")["epochs"]


def test_cache_compatibility_and_integrity(tmp_path):
    calls = []
    def compute():
        calls.append(1)
        return {"x": np.arange(3)}
    key = {"kind": "test", "checkpoint": "v0", "max_length": 32, "labels": [0, 1], "tokenizer": "test"}
    a, identity = array_cache(tmp_path, key, compute)
    b, other = array_cache(tmp_path, key, compute)
    assert identity == other and calls == [1]
    np.testing.assert_array_equal(a["x"], b["x"])
    for field in ("checkpoint", "max_length", "labels", "tokenizer"):
        changed = dict(key, **{field: "changed"})
        assert array_cache(tmp_path, changed, compute)[1] != identity
    target = tmp_path / identity / "arrays.npz"
    target.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Corrupt"):
        array_cache(tmp_path, key, compute)


def test_only_active_centroids_change_rcm_softmax_stays_fixed(tmp_path):
    frozen = dict(old_train=dict(embeddings=np.array([[1., 0.], [0., 1.]]), labels=np.array([0, 1])),
                  incoming_train=dict(embeddings=np.array([[-1., 0.], [1., 0.]]), ids=np.array(["a", "b"])),
                  old_test=dict(embeddings=np.array([[1., 0.]]), labels=np.array([0]),
                                ids=np.array(["test"]), predictions=np.array([0]), softmax=np.array([.25])))
    one = {"train": {"new": [{"cve_id": "a", "label": 2}]}}
    two = {"train": {"new": [{"cve_id": "a", "label": 2}, {"cve_id": "b", "label": 3}]}}
    meta = dict(cwe_to_active_id={"oldA": 0, "oldB": 1, "newA": 2}, incoming_train_ids=["a"])
    a, key_a = subset_scores(tmp_path, frozen, {"v0": "fixed"}, one, meta, 2)
    meta2 = dict(cwe_to_active_id={**meta["cwe_to_active_id"], "newB": 3}, incoming_train_ids=["a", "b"])
    b, key_b = subset_scores(tmp_path, frozen, {"v0": "fixed"}, two, meta2, 2)
    assert a["rcm"].tolist() == [-2.] and b["rcm"].tolist() == [0.]
    np.testing.assert_array_equal(a["softmax_margin_risk"], b["softmax_margin_risk"])
    assert key_a != key_b
    assert subset_scores(tmp_path, frozen, {"v0": "fixed"}, one, meta, 2)[1] == key_a


def test_metrics_denominators_ties_and_nulls():
    assert stable_order([1, 1, 2], ["b", "a", "z"]).tolist() == [2, 1, 0]
    a = paired_ranking([0, 1, 1], [1, 1, 0], [0, 0, 1], ["b", "a", "c"], budgets=[5, 10, 100])
    assert a["rcm"]["recall_at_5pct"] == .5
    assert a["comparisons"][0]["tests_selected"] == 1
    assert a["comparisons"][0]["additional_regressions"] == 0
    assert a["comparisons"][-1]["rcm_recall"] == 1
    zero = method_metrics([0, 0], [.2, .3], ["b", "a"])
    assert zero["average_precision"] is None and zero["recall_at_5pct"] is None
    assert zero["precision_at_5pct"] == 0 and "No observed" in zero["undefined_reason"]
    empty = method_metrics([], [], [])
    assert empty["budgets"][0]["tests_selected"] == 0
    assert empty["precision_at_5pct"] is None
    assert method_metrics([1, 1], [1, 0], ["a", "b"])["auroc"] is None


def test_evaluation_excludes_originally_incorrect_and_reports_behavior():
    rows = [dict(cve_id=c, cwe_id=f"CWE-{label}", label=label) for c, label in [("a", 0), ("b", 1), ("c", 0), ("d", 1)]]
    new_rows = [dict(cve_id="e", cwe_id="CWE-2", label=2)]
    scores = dict(old_predictions=np.array([0, 1, 1, 1]), labels=np.array([0, 1, 0, 1]),
                  ids=np.array(["a", "b", "c", "d"]), rcm=np.array([.9, .8, 1., .1]),
                  softmax_margin_risk=np.array([.3, .8, 1., .9]), incoming_similarity=np.ones(4),
                  own_similarity=np.array([.1, .2, 0, .9]), predicted_culprit=np.array([2]*4))
    metrics, examples, curve = evaluate_run(rows, new_rows, np.array([2, 0, 2, 1]), np.array([2]), scores,
                                           {"CWE-0": 0, "CWE-1": 1, "CWE-2": 2}, bootstrap_repetitions=0)
    b = metrics["behavior"]
    assert b["negative_flips"] == 2 and b["eligible_old_tests"] == 3
    assert b["negative_flip_rate_all_old"] == .5
    assert b["negative_flip_rate_previously_correct"] == 2/3
    assert b["old_to_incoming_flips"] == b["old_to_old_flips"] == 1
    assert metrics["ranking"]["rcm"]["recall_at_5pct"] == .5
    assert examples[2]["eligible"] == examples[2]["negative_flip"] == 0
    assert max(r["tests_selected"] for r in curve) == 3


def test_paired_bootstrap_reproducible_and_degenerate():
    args = ([1, 0, 1, 0], [4, 3, 2, 1], [1, 2, 3, 4], ["a", "b", "c", "d"])
    a = bootstrap(*args, repetitions=20, seed=1)
    assert a == bootstrap(*args, repetitions=20, seed=1)
    assert a["intervals"]["recall_at_5pct"]["replicates_used"] > 0
    zero = bootstrap([0], [.2], [.3], ["a"], repetitions=5, seed=1)
    assert zero["intervals"]["recall_at_5pct"]["lower"] is None
    assert zero["zero_positive_resamples"] == 5


def test_completion_requires_config_and_artifact_integrity(tmp_path):
    directory = tmp_path / "run"
    key = claim(directory, {"seed": 43}, False)
    assert not is_complete(directory, key)
    write_json(directory / "metrics.json", {"x": 1})
    mark_complete(directory, key, ["metrics.json"])
    assert is_complete(directory, key)
    assert claim(directory, {"seed": 43}, True) == key
    with pytest.raises(ValueError, match="Incompatible"):
        claim(directory, {"seed": 44}, True)
    with pytest.raises(ValueError, match="--resume"):
        claim(directory, {"seed": 43}, False)
    write_json(directory / "metrics.json", {"x": 2})
    assert not is_complete(directory, key)


def test_initialization_preserves_v0_and_fresh_uses_pretrained(tmp_path):
    import torch
    from transformers import BertConfig, BertForSequenceClassification
    from rcm.experiments.training import initialize_model
    torch.set_num_threads(1)
    config = BertConfig(vocab_size=20, hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=12, num_labels=2)
    pretrained = BertForSequenceClassification(config)
    v0 = BertForSequenceClassification(config)
    with torch.no_grad():
        for p in pretrained.bert.parameters():
            p.fill_(.125)
        for p in v0.bert.parameters():
            p.fill_(.75)
        v0.classifier.weight.fill_(3)
        v0.classifier.bias.fill_(2)
    pretrained.save_pretrained(tmp_path / "pretrained")
    v0.save_pretrained(tmp_path / "v0")
    for strategy in ("replay_continuation", "full_data_continuation"):
        updated = initialize_model(strategy, tmp_path / "v0", tmp_path / "pretrained", {"a": 0, "b": 1, "c": 2})
        assert updated.classifier.out_features == 3
        for key, value in v0.bert.state_dict().items():
            assert torch.equal(value, updated.bert.state_dict()[key])
        assert torch.equal(v0.classifier.weight, updated.classifier.weight[:2])
        assert torch.equal(v0.classifier.bias, updated.classifier.bias[:2])
    fresh = initialize_model("fresh_training", tmp_path / "v0", tmp_path / "pretrained", {"a": 0, "b": 1, "c": 2})
    for key, value in pretrained.bert.state_dict().items():
        assert torch.equal(value, fresh.bert.state_dict()[key])
    assert not torch.equal(fresh.classifier.weight[:2], v0.classifier.weight)


@pytest.mark.parametrize("crash_step", [1, 2])
@pytest.mark.parametrize("strategy", ["v0", "replay_continuation"])
def test_interrupted_training_resumes_optimizer_rng_and_selection(tmp_path, monkeypatch, crash_step, strategy):
    import torch
    from transformers import AutoModelForSequenceClassification, Trainer, TrainerCallback
    from rcm.experiments.smoke import create_fixture
    from rcm.experiments.training import train_model
    torch.set_num_threads(1)
    source, pretrained = create_fixture(tmp_path / "fixture")
    data_path = tmp_path / "data"
    prepare_cve_splits(source, data_path, old_count=2, new_count=3)
    _, splits, _ = load_prepared(data_path)
    settings = training_settings(resolve_config({"training": {"default": {
        "epochs": 2, "batch_size": 8, "grad_accum": 2, "max_length": 32,
        "save_steps": 1, "logging_steps": 1}}}), "v0")
    kwargs = dict(strategy="v0", v0_path=None, pretrained_path=pretrained, tokenizer_path=pretrained,
                  label_to_id={"CWE-100": 0, "CWE-101": 1}, old_count=2,
                  train_rows=splits["train"]["old"], val_rows=splits["val"]["old"],
                  settings=settings, seed=42, identity_context={"test": True}, device="cpu")
    if strategy == "replay_continuation":
        from rcm.experiments.training import initialize_model
        seed_v0 = tmp_path / "seed_v0"
        initialize_model("v0", None, pretrained, kwargs["label_to_id"]).save_pretrained(seed_v0)
        kwargs.update(strategy=strategy, v0_path=seed_v0,
                      label_to_id={"CWE-100": 0, "CWE-101": 1, "CWE-102": 2},
                      train_rows=splits["train"]["old"] + [r for r in splits["train"]["new"] if r["label"] == 2],
                      val_rows=splits["val"]["old"] + [r for r in splits["val"]["new"] if r["label"] == 2])
    full, summary = train_model(tmp_path / "full", **kwargs)
    original_train = Trainer.train
    class Crash(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.global_step == crash_step:
                raise RuntimeError("simulated interruption")
    def interrupted(self, *args, **kwargs):
        self.add_callback(Crash())
        return original_train(self, *args, **kwargs)
    monkeypatch.setattr(Trainer, "train", interrupted)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        train_model(tmp_path / "resumed", **kwargs)
    monkeypatch.setattr(Trainer, "train", original_train)
    partial = tmp_path / "resumed" / "trainer" / f"checkpoint-{crash_step + 1}"
    partial.mkdir(exist_ok=True)
    (partial / "trainer_state.json").write_text("incomplete checkpoint")
    restored, resumed_summary = train_model(tmp_path / "resumed", resume=True, **kwargs)
    assert resumed_summary["resumed_from"].endswith(f"checkpoint-{crash_step}")
    assert resumed_summary["examples_processed"] == summary["examples_processed"] == 2 * len(kwargs["train_rows"])
    assert resumed_summary["actual_training_steps"] == summary["actual_training_steps"]
    assert resumed_summary["selected_epoch"] == summary["selected_epoch"]
    a = AutoModelForSequenceClassification.from_pretrained(full).state_dict()
    b = AutoModelForSequenceClassification.from_pretrained(restored).state_dict()
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
    final_step = summary["actual_training_steps"]
    full_final = AutoModelForSequenceClassification.from_pretrained(tmp_path / "full" / "trainer" / f"checkpoint-{final_step}").state_dict()
    resumed_final = AutoModelForSequenceClassification.from_pretrained(tmp_path / "resumed" / "trainer" / f"checkpoint-{final_step}").state_dict()
    for k in full_final:
        torch.testing.assert_close(full_final[k], resumed_final[k], rtol=0, atol=0)


def test_offline_end_to_end_suite_and_verified_resume(tmp_path):
    from rcm.experiments.suite import run_suite
    cfg = read_json("configs/experiment_smoke.json")
    cfg["output_dir"] = str(tmp_path / "suite")
    first = run_suite(cfg, profile="smoke", resume=True)
    assert first["completed"] == 9 and first["complete"]
    root = tmp_path / "suite"
    runs = [read_json(p / "metrics.json") for p in map(Path, first["run_directories"])]
    assert len({r["score_identity"] for r in runs}) == 3
    by_count = {}
    softmax = None
    for directory in map(Path, first["run_directories"]):
        config = read_json(directory / "identity.json")["config"]
        count = config["incoming_count"]
        examples = list(csv.DictReader((directory / "old_test_regressions.csv").open()))
        scores = [(r["cve_id"], r["rcm"], r["softmax_margin_risk"]) for r in examples]
        if count in by_count:
            assert scores == by_count[count]
        by_count[count] = scores
        baseline = [r[2] for r in scores]
        if softmax is not None:
            assert softmax == baseline
        softmax = baseline
        if config["strategy"] in ("full_data_continuation", "fresh_training"):
            training_config = read_json(directory / "training" / "identity.json")["config"]
            partner = [p for p in map(Path, first["run_directories"])
                       if read_json(p / "identity.json")["config"]["incoming_count"] == count
                       and read_json(p / "identity.json")["config"]["strategy"] == "full_data_continuation"][0]
            full_config = read_json(partner / "training" / "identity.json")["config"]
            assert training_config["train_ids"] == full_config["train_ids"]
            assert training_config["validation_ids"] == full_config["validation_ids"]
    assert len(list((root / "summary").glob("*.png"))) == 4
    mtimes = {p: p.stat().st_mtime_ns for p in root.glob("runs/*/metrics.json")}
    again = run_suite(cfg, profile="smoke", resume=True)
    assert again["complete"] and again["run_directories"] == first["run_directories"]
    assert mtimes == {p: p.stat().st_mtime_ns for p in mtimes}


def test_colab_notebook_code_cells_are_valid_python():
    notebook = read_json("notebooks/run_experiments_colab.ipynb")
    assert notebook["nbformat"] == 4
    code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    for i, cell in enumerate(code_cells):
        compile("".join(cell["source"]), f"colab_cell_{i}", "exec")
        assert cell["outputs"] == []
    assert "SMOKE = True" in "".join(code_cells[0]["source"])
