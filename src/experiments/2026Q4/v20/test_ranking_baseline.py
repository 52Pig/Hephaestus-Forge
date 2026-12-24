import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from ranking_baseline import composite_score, industry_neutral_score, percentile_rank


def test_rank_uses_only_valid_rows():
    result = percentile_rank([1.0, 3.0, 2.0, 99.0], [True, True, True, False])
    assert np.allclose(result[:3], [0.0, 1.0, 0.5])
    assert np.isnan(result[3])


def test_industry_neutrality_removes_group_level_offset():
    result = industry_neutral_score(
        {"momentum": [1.0, 2.0, 10.0, 11.0]},
        ["A", "A", "B", "B"],
        [True, True, True, True],
    )
    assert result[0] < result[1]
    assert result[2] < result[3]


def test_invalid_shape_is_rejected():
    with pytest.raises(ValueError):
        industry_neutral_score({"x": [1, 2]}, ["A"], [True])


def test_composite_prefers_lower_volatility_and_higher_liquidity():
    score = composite_score([1, 2, 3], [3, 2, 1], [1, 2, 3], [True, True, True])
    assert score[2] > score[0]
