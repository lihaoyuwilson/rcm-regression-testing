import numpy as np
import pytest

from rcm.evaluation import ranking_metrics, class_flip_report


def test_perfect_ranking():
    result = ranking_metrics([1, 1, 0, 0], [4, 3, 2, 1], top_fractions=(0.5,))
    assert result["auroc"] == 1.0
    assert result["average_precision"] == 1.0
    assert result["recall_at_50pct"] == 1.0
    assert result["tests_for_80pct_flip_recall"] == 2


def test_reverse_ranking():
    result = ranking_metrics([1, 1, 0, 0], [1, 2, 3, 4])
    assert result["auroc"] == 0.0
    assert result["budget_for_80pct_flip_recall"] == 1.0


def test_auc_ties():
    result = ranking_metrics([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5])
    assert result["auroc"] == 0.5


def test_no_positives():
    with pytest.raises(ValueError, match="No negative flips"):
        ranking_metrics([0, 0], [0.1, 0.2])


def test_per_class():
    r = class_flip_report([0, 0, 1], [1, 1, 1], [1, 0, 0], {0: "CWE-79", 1: "CWE-89"})
    assert r[0]["negative_flips"] == 1
    assert r[0]["conditional_flip_rate"] == 0.5
    assert r[1]["conditional_flip_rate"] == 0.0
