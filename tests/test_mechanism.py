import numpy as np
import pytest

from rcm.mechanism import (
    parse_eligible, score_arrays, flip_masks, metrics_by_type,
    subtype_discovery_at_global_budget, missed_examples,
)


def rows():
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


def test_filter_and_decomposition():
    r = parse_eligible(rows(), 2)
    assert len(r) == 3
    s = score_arrays(r)
    assert np.allclose(s["RCM"], s["Incoming A"] + s["Own distance -B"])
    assert np.allclose(s["Own distance -B"], [-.1, -.7, -.7])


def test_flip_types_and_global_budget():
    r = parse_eligible(rows(), 2)
    s = score_arrays(r)
    kinds = flip_masks(r, 2)
    assert [int(kinds[k].sum()) for k in ("all_flips", "old_to_incoming", "old_to_old")] == [2, 1, 1]
    report = subtype_discovery_at_global_budget(kinds, s, budgets=(.10,))
    rcm = next(v for v in report if v["method"] == "RCM")
    assert rcm["tests_run"] == 1
    assert rcm["old_to_incoming_found"] == 1
    assert rcm["old_to_old_found"] == 0


def test_subtype_metrics_no_cross_contamination():
    r = parse_eligible(rows(), 2)
    result = metrics_by_type(flip_masks(r, 2), score_arrays(r))
    assert result["old_to_incoming"]["positives"] == 1
    assert result["old_to_incoming"]["unchanged"] == 1
    assert result["old_to_old"]["positives"] == 1


def test_missed_samples():
    r = parse_eligible(rows(), 2)
    s = score_arrays(r)
    masks = flip_masks(r, 2)
    missing = missed_examples(r, masks, s)
    assert len(missing) == 1
    assert missing[0]["cve_id"] == "b"


def test_invalid_old_correctness():
    bad = rows()
    bad[0]["old_correct"] = "0"
    with pytest.raises(ValueError, match="old correctness"):
        parse_eligible(bad, 2)
