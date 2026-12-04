import csv
import sys

import numpy as np
import pytest

pytest.importorskip("pandas")

from rcm.hybrid_rankings import hybrid_scores, order_to_scores
from rcm.workflows.score_old_margin import old_margin_components


def ranking(scores):
    return list(np.argsort(-np.asarray(scores), kind="stable"))


def test_rcm_softmax_alternates_and_skips_duplicates():
    ids = ["a", "b", "c", "d"]
    rcm = [4, 3, 2, 1]        # a b c d
    soft = [3, 1, 4, 2]       # c a d b
    out = hybrid_scores(ids, rcm, soft)
    assert [ids[i] for i in ranking(out["RCM + Softmax"])] == ["a", "c", "b", "d"]
    assert set(out) == {"RCM + Softmax"}


def test_rcm3_is_max_of_rcm_and_old_margin():
    ids = ["a", "b", "c"]
    out = hybrid_scores(ids, [0.1, -0.2, 0.0], [0.5, 0.4, 0.3], old_margin=[-0.5, 0.3, -0.1])
    assert np.allclose(out["RCM3"], [0.1, 0.3, 0.0])
    assert [ids[i] for i in ranking(out["RCM3 + Softmax"])] == ["b", "a", "c"]


def test_order_to_scores_reproduces_order():
    assert ranking(order_to_scores([2, 0, 1])) == [2, 0, 1]


def test_old_margin_components_excludes_own_class():
    centroids = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    z = np.array([[1.0, 0.1], [0.1, 1.0]])
    own, closest_sim, closest = old_margin_components(z, [0, 2], centroids)
    assert closest.tolist() == [2, 1]
    assert own[0] > 0.99 and closest_sim[0] < own[0]


def test_compare_hybrids_on_seed42_runs(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from test_rq3_compare import fake_run
    from rcm.workflows import compare_hybrids
    from rcm.workflows.rq3_runs import replay_dir
    monkeypatch.chdir(tmp_path)
    fake_run(replay_dir(42, "0.05"), 42)
    fake_run(replay_dir(42, "0.01"), 42, "0.01", shift=1)
    margin = tmp_path / "outputs/preupdate_seed42/old_margin_scores.csv"
    margin.parent.mkdir(parents=True)
    with margin.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cve_id", "own_similarity", "closest_old_similarity", "closest_old_label", "old_margin"])
        for i in range(60):
            w.writerow([f"CVE-{i:03d}", 0.9, 0.5, 1, np.sin(i)])
    monkeypatch.setattr(sys, "argv", ["x"])
    compare_hybrids.main()
    with (tmp_path / "outputs/hybrid_seed42/hybrid_rankings.csv").open() as f:
        rows = list(csv.DictReader(f))
    methods = {r["method"] for r in rows}
    assert {"RCM", "Softmax margin", "RCM + Softmax", "RCM3", "RCM3 + Softmax"} <= methods
    assert {r["run"] for r in rows} == {"core: 22 classes, 5% replay", "replay 1%"}
    assert all(0 <= float(r["apfd"]) <= 1 for r in rows)
