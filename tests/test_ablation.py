import pytest
import numpy as np

from rcm.ablation import evaluate_subset, paired_bootstrap, prepare_ablation


def records():
    return [
        {"cve_id": "a", "old_correct": "1", "true_label": "0",
         "negative_flip": "1", "rcm": ".9", "softmax_margin_risk": ".1"},
        {"cve_id": "b", "old_correct": "1", "true_label": "0",
         "negative_flip": "0", "rcm": ".3", "softmax_margin_risk": ".7"},
        {"cve_id": "c", "old_correct": "1", "true_label": "1",
         "negative_flip": "1", "rcm": ".8", "softmax_margin_risk": ".2"},
        {"cve_id": "d", "old_correct": "1", "true_label": "1",
         "negative_flip": "0", "rcm": ".2", "softmax_margin_risk": ".8"},
        {"cve_id": "e", "old_correct": "0", "true_label": "0",
         "negative_flip": "0", "rcm": ".99", "softmax_margin_risk": ".99"},
    ]


def test_eligible_and_exclusion():
    y, r, s = prepare_ablation(records(), {"CWE-770": 0, "CWE-787": 1}, [])
    assert len(y) == 4
    assert y.tolist() == [True, False, True, False]
    y2, r2, _ = prepare_ablation(records(), {"CWE-770": 0, "CWE-787": 1}, ["CWE-770"])
    assert len(y2) == 2 and y2.sum() == 1
    assert r2.tolist() == [.8, .2]


def test_both_methods_same_population():
    y, r, s = prepare_ablation(records(), {"CWE-770": 0, "CWE-787": 1}, [])
    result = evaluate_subset(y, r, s)
    assert result["rcm"]["auroc"] == 1.
    assert result["softmax"]["auroc"] == 0.
    assert result["delta_rcm_minus_softmax"]["auroc"] == 1.


def test_paired_bootstrap_reproducible():
    y, r, s = prepare_ablation(records(), {"CWE-770": 0, "CWE-787": 1}, [])
    a = paired_bootstrap(y, r, s, replicates=25, seed=5)
    b = paired_bootstrap(y, r, s, replicates=25, seed=5)
    assert a == b
    assert 0 < a["intervals"]["average_precision"]["replicates_used"] <= 25


def test_unknown_exclusion():
    with pytest.raises(ValueError, match="Unknown CWE"):
        prepare_ablation(records(), {"CWE-770": 0}, ["CWE-999"])
