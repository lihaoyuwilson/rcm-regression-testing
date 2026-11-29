import numpy as np
import pandas as pd
import pytest
from scripts.analyze_rq2_apfd import evaluate_ranking


def test_apfd_early_and_late():
    assert evaluate_ranking(pd.DataFrame({'negative_flip': [1, 0, 0, 0]}))['APFD'] == pytest.approx(.875)
    assert evaluate_ranking(pd.DataFrame({'negative_flip': [0, 0, 0, 1]}))['APFD'] == pytest.approx(.125)


def test_apfd_matches_discovery_area():
    flips = np.array([0, 1, 0, 1, 1, 0])
    result = evaluate_ranking(pd.DataFrame({'negative_flip': flips}))
    curve = np.r_[0, np.cumsum(flips) / flips.sum()]
    expected = np.sum((curve[:-1] + curve[1:]) / 2) / len(flips)
    assert result['APFD'] == pytest.approx(expected)


def test_budget_rounding_and_80_percent():
    result = evaluate_ranking(pd.DataFrame({'negative_flip': [1, 0, 1, 0, 0]}))
    assert result['Recall@1%'] == .5
    assert result['Tests_for_80%'] == 3
    assert result['Budget_for_80%'] == .6


def test_no_flips_is_undefined():
    with pytest.raises(ValueError):
        evaluate_ranking(pd.DataFrame({'negative_flip': [0, 0]}))
