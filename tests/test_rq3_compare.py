import csv
import json
import sys

import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("scipy")

from rcm.workflows import compare_incoming, compare_replay, compare_strategy
from rcm.workflows.rq3_runs import (
    REPLAY_FRACTIONS, STRATEGIES, incoming_update_dir, replay_dir, strategy_dir, update_dir,
)

FIELDS = ["cve_id", "true_label", "old_prediction", "old_correct", "rcm", "softmax_margin_risk",
          "incoming_similarity", "updated_prediction", "negative_flip"]


def fake_run(path, seed, fraction="0.05", shift=0):
    rng = np.random.default_rng(seed * 100 + shift)
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(60):
        true = i % 5
        old = true if i % 6 else (true + 1) % 5
        risk = rng.random()
        flipped = old == true and risk > 0.7
        new = (true + 1) % 5 if flipped else true
        rows.append({"cve_id": f"CVE-{i:03d}", "true_label": true, "old_prediction": old,
                     "old_correct": int(old == true), "rcm": risk + rng.normal(0, .1),
                     "softmax_margin_risk": risk + rng.normal(0, .3), "incoming_similarity": rng.random(),
                     "updated_prediction": new, "negative_flip": int(flipped)})
    with (path / "old_test_regressions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (path / "run_config.json").write_text(json.dumps({"seed": seed, "replay_fraction": float(fraction)}))
    (path / "summary.json").write_text(json.dumps({"updated_old_accuracy": .8, "updated_new_accuracy": .7}))


def run_main(module, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["x", "--seeds", "0", "21", *argv])
    module.main()


def test_replay_and_strategy_comparisons(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for seed in (0, 21):
        for i, fraction in enumerate(REPLAY_FRACTIONS):
            fake_run(replay_dir(seed, fraction), seed, fraction, shift=i)
        for i, strategy in enumerate(STRATEGIES):
            if strategy != "replay_continuation":
                fake_run(strategy_dir(seed, strategy), seed, shift=10 + i)
    run_main(compare_replay, monkeypatch)
    run_main(compare_strategy, monkeypatch)
    for name, levels in [("rq3_replay_comparison", 4), ("rq3_strategy_comparison", 3)]:
        with (tmp_path / "outputs" / name / "aggregate_metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        paired = [r for r in rows if r["method"] == "RCM minus Softmax" and r["metric"] == "auroc"]
        assert len(paired) == levels and all(r["seeds"] == "0 21" for r in paired)
        assert (tmp_path / "outputs" / name).glob("*_comparison.png")


def test_incoming_comparison(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for size in (3, 5):
        candidate = tmp_path / "outputs" / f"incoming_{size}_subsetseed42_1"
        (candidate / "data").mkdir(parents=True)
        (candidate / "data/manifest.json").write_text(json.dumps({"incoming_cwes": [f"CWE-{i}" for i in range(size)]}))
        for seed in (0, 21):
            fake_run(incoming_update_dir(candidate, seed), seed, shift=size)
    for seed in (0, 21):
        fake_run(update_dir(seed), seed)
    run_main(compare_incoming, monkeypatch)
    out = tmp_path / "outputs/rq3_incoming_comparison"
    assert json.loads((out / "change_correlation.json").read_text())["all_runs"]["n"] == 6
    with (out / "runs.csv").open() as f:
        assert [r["incoming_classes"] for r in csv.DictReader(f)][::2] == ["3", "5", "22 (all)"]


def test_mismatched_cohort_is_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for seed in (0, 21):
        for fraction in REPLAY_FRACTIONS:
            fake_run(replay_dir(seed, fraction), seed, fraction)
    path = replay_dir(21, "0.01") / "old_test_regressions.csv"
    text = path.read_text().replace("CVE-000", "CVE-999")
    path.write_text(text)
    with pytest.raises(ValueError, match="cohort"):
        run_main(compare_replay, monkeypatch)
