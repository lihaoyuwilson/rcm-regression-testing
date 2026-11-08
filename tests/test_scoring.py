"""Consolidated tests grouped by functionality; original assertions retained."""

# ===== Original test_scoring.py =====
import numpy as np
import pytest

from rcm import score_rcm, negative_flip_labels


def test_test_scoring_rcm_and_culprit():
    result = score_rcm(
        np.array([[1., 0.], [0., 1.]]),
        np.array([10, 20]),
        np.array([[1., 0.], [0., 1.]]),
        np.array([10, 20]),
        np.array([[0.8, 0.6], [0.1, 0.995]]),
        np.array([30, 40]),
    )
    assert result["rcm"].shape == (2,)
    assert result["predicted_culprit"].tolist() == [30, 40]
    assert np.all(result["rcm"] <= 0)
    np.testing.assert_allclose(result["rcm"], result["incoming_similarity"] - result["own_similarity"])


def test_test_scoring_negative_flip():
    y = np.array([0, 1, 2, 3])
    old = np.array([0, 1, 0, 3])
    new = np.array([1, 1, 2, 0])
    assert negative_flip_labels(y, old, new).tolist() == [True, False, False, True]


def test_test_scoring_invalid_dimension():
    with pytest.raises(ValueError):
        score_rcm(np.ones((2, 3)), [1, 1], np.ones((1, 2)), [1], np.ones((1, 2)), [2])


def test_test_scoring_missing_class_centroid():
    with pytest.raises(ValueError, match="Missing old class centroid"):
        score_rcm(np.array([[1., 0.]]), [9], np.array([[1., 0.]]), [1], np.array([[0., 1.]]), [2])
