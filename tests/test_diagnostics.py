import numpy as np
import pytest

from rcm.diagnostics import (
    rank_order, recall_at_budget, find_budget_advantage_regions,
    per_class_diagnostics, destination_summary,
)


def test_budget_counts_and_monotonicity():
    y = np.asarray([1, 0, 1, 0, 0], dtype=bool)
    order = rank_order([5, 4, 3, 2, 1])
    a = recall_at_budget(y, order, 20)
    b = recall_at_budget(y, order, 60)
    assert a == {"budget_pct": 20., "tests_run": 1, "flips_found": 1,
                 "recall": 0.5, "precision": 1.0}
    assert b["flips_found"] == 2
    assert recall_at_budget(y, order, 100)["recall"] == 1


def test_budget_comparison():
    flips = [1, 0, 1, 0]
    a = rank_order([4, 1, 3, 2])
    b = rank_order([1, 4, 2, 3])
    regions = find_budget_advantage_regions(flips, a, b)
    assert any(r["relation"] == "RCM ahead" for r in regions)
    assert regions[-1]["end_budget_pct"] == 100


def test_per_cwe_global_selection():
    rows = [
        {"true_label": 0, "negative_flip": 1, "rcm": .7},
        {"true_label": 0, "negative_flip": 0, "rcm": .2},
        {"true_label": 1, "negative_flip": 1, "rcm": .6},
        {"true_label": 1, "negative_flip": 0, "rcm": .1},
    ]
    rankings = {"RCM": rank_order([.7, .2, .6, .1])}
    output = per_class_diagnostics(rows, rankings, {0: "CWE-79", 1: "CWE-89"},
                                   budget_pct=25)
    assert output[0]["negative_flips"] == 1
    assert output[0]["rcm_flips_found_at_25pct"] == 1
    assert output[1]["rcm_flips_found_at_25pct"] == 0
    assert output[1]["rcm_class_flip_recall_at_25pct"] == 0


def test_destination_not_causality():
    rows = [
        {"negative_flip": 1, "updated_prediction": 30},
        {"negative_flip": 1, "updated_prediction": 3},
        {"negative_flip": 0, "updated_prediction": 31},
    ]
    result = destination_summary(rows, 25)
    assert result["flips_into_incoming"] == 1
    assert result["flips_into_other_old"] == 1


def test_reject_invalid_order():
    with pytest.raises(ValueError, match="permutation"):
        recall_at_budget([1, 0], [0, 0], 10)
