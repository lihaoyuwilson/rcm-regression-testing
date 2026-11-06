import numpy as np
import pytest

from rcm.diagnosis import topk_incoming, destination_metrics, class_risk_association


def test_topk_cosine():
    z = np.array([[1., 0.], [0., 1.]])
    centroids = np.array([[1., 0.], [0., 1.], [-1., 0.]])
    result = topk_incoming(z, centroids, [25, 26, 27], k=3)
    assert result.shape == (2, 3)
    assert result[0].tolist() == [25, 26, 27]
    assert result[1, 0] == 26


def test_destination_baselines():
    dest = np.array([25, 26, 26, 27])
    nearest = np.array([[25, 26, 27], [25, 26, 27], [26, 25, 27], [25, 26, 27]])
    scores = destination_metrics(dest, nearest, 25, [26, 25, 27, 28])
    assert scores["rcm_top1_matches"] == 2
    assert scores["rcm_topk_matches"] == 4
    assert scores["training_frequency_top1_accuracy"] == .5
    assert scores["uniform_random_expected_topk"] == .75


def test_risk_correlation():
    labels = [0, 0, 1, 1, 2, 2]
    old_ok = [1] * 6
    flips = [1, 1, 0, 1, 0, 0]
    risks = [.9, .8, .5, .6, .1, .2]
    rows, stats = class_risk_association(labels, old_ok, flips, risks, range(3))
    assert len(rows) == 3
    assert stats["spearman_rho"] == 1.


def test_reject_invalid_dimensions():
    with pytest.raises(ValueError, match="aligned 2D"):
        topk_incoming(np.ones((2, 3)), np.ones((3, 4)), [25, 26, 27])
