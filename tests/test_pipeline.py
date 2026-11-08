"""Consolidated tests grouped by functionality; original assertions retained."""

# ===== Original test_evaluation.py =====
import numpy as np
import pytest

from rcm.evaluation import ranking_metrics, class_flip_report


def test_test_evaluation_perfect_ranking():
    result = ranking_metrics([1, 1, 0, 0], [4, 3, 2, 1], top_fractions=(0.5,))
    assert result["auroc"] == 1.0
    assert result["average_precision"] == 1.0
    assert result["recall_at_50pct"] == 1.0
    assert result["tests_for_80pct_flip_recall"] == 2


def test_test_evaluation_reverse_ranking():
    result = ranking_metrics([1, 1, 0, 0], [1, 2, 3, 4])
    assert result["auroc"] == 0.0
    assert result["budget_for_80pct_flip_recall"] == 1.0


def test_test_evaluation_auc_ties():
    result = ranking_metrics([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5])
    assert result["auroc"] == 0.5


def test_test_evaluation_no_positives():
    with pytest.raises(ValueError, match="No negative flips"):
        ranking_metrics([0, 0], [0.1, 0.2])


def test_test_evaluation_per_class():
    r = class_flip_report([0, 0, 1], [1, 1, 1], [1, 0, 0], {0: "CWE-79", 1: "CWE-89"})
    assert r[0]["negative_flips"] == 1
    assert r[0]["conditional_flip_rate"] == 0.5
    assert r[1]["conditional_flip_rate"] == 0.0


# ===== Original test_diagnostics.py =====
import numpy as np
import pytest

from rcm.analysis import (
    rank_order, recall_at_budget, find_budget_advantage_regions,
    per_class_diagnostics, destination_summary,
)


def test_test_diagnostics_budget_counts_and_monotonicity():
    y = np.asarray([1, 0, 1, 0, 0], dtype=bool)
    order = rank_order([5, 4, 3, 2, 1])
    a = recall_at_budget(y, order, 20)
    b = recall_at_budget(y, order, 60)
    assert a == {"budget_pct": 20., "tests_run": 1, "flips_found": 1,
                 "recall": 0.5, "precision": 1.0}
    assert b["flips_found"] == 2
    assert recall_at_budget(y, order, 100)["recall"] == 1


def test_test_diagnostics_budget_comparison():
    flips = [1, 0, 1, 0]
    a = rank_order([4, 1, 3, 2])
    b = rank_order([1, 4, 2, 3])
    regions = find_budget_advantage_regions(flips, a, b)
    assert any(r["relation"] == "RCM ahead" for r in regions)
    assert regions[-1]["end_budget_pct"] == 100


def test_test_diagnostics_per_cwe_global_selection():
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


def test_test_diagnostics_destination_not_causality():
    rows = [
        {"negative_flip": 1, "updated_prediction": 30},
        {"negative_flip": 1, "updated_prediction": 3},
        {"negative_flip": 0, "updated_prediction": 31},
    ]
    result = destination_summary(rows, 25)
    assert result["flips_into_incoming"] == 1
    assert result["flips_into_other_old"] == 1


def test_test_diagnostics_reject_invalid_order():
    with pytest.raises(ValueError, match="permutation"):
        recall_at_budget([1, 0], [0, 0], 10)


# ===== Original test_ablation.py =====
import pytest
import numpy as np

from rcm.analysis import evaluate_subset, paired_bootstrap, prepare_ablation


def helper_ablation_records():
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


def test_test_ablation_eligible_and_exclusion():
    y, r, s = prepare_ablation(helper_ablation_records(), {"CWE-770": 0, "CWE-787": 1}, [])
    assert len(y) == 4
    assert y.tolist() == [True, False, True, False]
    y2, r2, _ = prepare_ablation(helper_ablation_records(), {"CWE-770": 0, "CWE-787": 1}, ["CWE-770"])
    assert len(y2) == 2 and y2.sum() == 1
    assert r2.tolist() == [.8, .2]


def test_test_ablation_both_methods_same_population():
    y, r, s = prepare_ablation(helper_ablation_records(), {"CWE-770": 0, "CWE-787": 1}, [])
    result = evaluate_subset(y, r, s)
    assert result["rcm"]["auroc"] == 1.
    assert result["softmax"]["auroc"] == 0.
    assert result["delta_rcm_minus_softmax"]["auroc"] == 1.


def test_test_ablation_paired_bootstrap_reproducible():
    y, r, s = prepare_ablation(helper_ablation_records(), {"CWE-770": 0, "CWE-787": 1}, [])
    a = paired_bootstrap(y, r, s, replicates=25, seed=5)
    b = paired_bootstrap(y, r, s, replicates=25, seed=5)
    assert a == b
    assert 0 < a["intervals"]["average_precision"]["replicates_used"] <= 25


def test_test_ablation_unknown_exclusion():
    with pytest.raises(ValueError, match="Unknown CWE"):
        prepare_ablation(helper_ablation_records(), {"CWE-770": 0}, ["CWE-999"])


# ===== Original test_diagnosis.py =====
import numpy as np
import pytest

from rcm.analysis import topk_incoming, destination_metrics, class_risk_association


def test_test_diagnosis_topk_cosine():
    z = np.array([[1., 0.], [0., 1.]])
    centroids = np.array([[1., 0.], [0., 1.], [-1., 0.]])
    result = topk_incoming(z, centroids, [25, 26, 27], k=3)
    assert result.shape == (2, 3)
    assert result[0].tolist() == [25, 26, 27]
    assert result[1, 0] == 26


def test_test_diagnosis_destination_baselines():
    dest = np.array([25, 26, 26, 27])
    nearest = np.array([[25, 26, 27], [25, 26, 27], [26, 25, 27], [25, 26, 27]])
    scores = destination_metrics(dest, nearest, 25, [26, 25, 27, 28])
    assert scores["rcm_top1_matches"] == 2
    assert scores["rcm_topk_matches"] == 4
    assert scores["training_frequency_top1_accuracy"] == .5
    assert scores["uniform_random_expected_topk"] == .75


def test_test_diagnosis_risk_correlation():
    labels = [0, 0, 1, 1, 2, 2]
    old_ok = [1] * 6
    flips = [1, 1, 0, 1, 0, 0]
    risks = [.9, .8, .5, .6, .1, .2]
    rows, stats = class_risk_association(labels, old_ok, flips, risks, range(3))
    assert len(rows) == 3
    assert stats["spearman_rho"] == 1.


def test_test_diagnosis_reject_invalid_dimensions():
    with pytest.raises(ValueError, match="aligned 2D"):
        topk_incoming(np.ones((2, 3)), np.ones((3, 4)), [25, 26, 27])


# ===== Original test_mechanism.py =====
import numpy as np
import pytest

from rcm.analysis import (
    parse_eligible, score_arrays, flip_masks, metrics_by_type,
    subtype_discovery_at_global_budget, missed_examples,
)


def helper_mechanism_rows():
    # Three eligible old-test samples: incoming flip, old-to-old flip, unchanged;
    # plus one originally incorrect test example excluded from evaluation.
    data = [
        ("a", 0, 0, 3, 1, 0.8, 0.9, 0.1, 0.5),
        ("b", 1, 1, 0, 1, -0.4, 0.3, 0.7, 0.9),
        ("c", 0, 0, 0, 0, -0.6, 0.1, 0.7, 0.1),
        ("d", 1, 0, 0, 0, 0.1, 0.4, 0.3, 0.4),
    ]
    out = []
    for cve, truth, old, updated, flip, rcm, a, b, softmax in data:
        out.append({
            "cve_id": cve, "true_label": str(truth), "old_prediction": str(old),
            "old_correct": str(int(old == truth)),
            "updated_prediction": str(updated), "negative_flip": str(flip),
            "rcm": str(rcm), "incoming_similarity": str(a),
            "own_similarity": str(b), "softmax_margin_risk": str(softmax),
        })
    return out


def test_test_mechanism_filter_and_decomposition():
    r = parse_eligible(helper_mechanism_rows(), 2)
    assert len(r) == 3
    s = score_arrays(r)
    assert np.allclose(s["RCM"], s["Incoming A"] + s["Own distance -B"])
    assert np.allclose(s["Own distance -B"], [-.1, -.7, -.7])


def test_test_mechanism_flip_types_and_global_budget():
    r = parse_eligible(helper_mechanism_rows(), 2)
    s = score_arrays(r)
    kinds = flip_masks(r, 2)
    assert [int(kinds[k].sum()) for k in ("all_flips", "old_to_incoming", "old_to_old")] == [2, 1, 1]
    report = subtype_discovery_at_global_budget(kinds, s, budgets=(.10,))
    rcm = next(v for v in report if v["method"] == "RCM")
    assert rcm["tests_run"] == 1
    assert rcm["old_to_incoming_found"] == 1
    assert rcm["old_to_old_found"] == 0


def test_test_mechanism_subtype_metrics_no_cross_contamination():
    r = parse_eligible(helper_mechanism_rows(), 2)
    result = metrics_by_type(flip_masks(r, 2), score_arrays(r))
    assert result["old_to_incoming"]["positives"] == 1
    assert result["old_to_incoming"]["unchanged"] == 1
    assert result["old_to_old"]["positives"] == 1


def test_test_mechanism_missed_samples():
    r = parse_eligible(helper_mechanism_rows(), 2)
    s = score_arrays(r)
    masks = flip_masks(r, 2)
    missing = missed_examples(r, masks, s)
    assert len(missing) == 1
    assert missing[0]["cve_id"] == "b"


def test_test_mechanism_invalid_old_correctness():
    bad = helper_mechanism_rows()
    bad[0]["old_correct"] = "0"
    with pytest.raises(ValueError, match="old correctness"):
        parse_eligible(bad, 2)
