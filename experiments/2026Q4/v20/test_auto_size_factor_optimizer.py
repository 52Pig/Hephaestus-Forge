import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from auto_size_factor_optimizer import (
    Candidate,
    MarketCapProvider,
    inverse_volatility_weights,
    score_day,
)


def test_size_blend_prefers_smaller_point_in_time_market_cap():
    day = {"date": "20200103", "signal_date": "20200102",
           "codes": ["A", "B", "C"], "scores": [3.0, 2.0, 1.0]}
    result = score_day(day, Candidate("size", size_weight=0.5),
                       {"A": 100.0, "B": 300.0, "C": 200.0})
    assert result["scores"][0] == 1.0
    assert result["scores"][1] == 0.25
    assert result["scores"][2] == 0.25


def test_size_data_is_requested_for_signal_date_not_execution_date(tmp_path: Path):
    source = tmp_path / "quant_data"
    first = source / "2020" / "hs_quant_base_20200102.json"
    following = source / "2020" / "hs_quant_base_20200103.json"
    first.parent.mkdir(parents=True)
    first.write_text(json.dumps({"A": {"i": {"circ_mv": 10.0}},
                                 "B": {"i": {"circ_mv": 20.0}}}) + "\n",
                     encoding="utf-8")
    following.write_text(json.dumps({"A": {"i": {"circ_mv": 999.0}}}) + "\n",
                         encoding="utf-8")
    day = {"date": "20200103", "signal_date": "20200102",
           "codes": ["A", "B"], "scores": [0.0, 0.0]}
    provider = MarketCapProvider(source)
    result = score_day(day, Candidate("size", size_weight=1.0),
                       provider.for_date(day["signal_date"]))
    assert result["scores"] == [1.0, 0.0]
    assert provider.for_date("20200103")["A"] == 999.0


def test_missing_market_cap_excludes_stock_instead_of_fabricating_rank():
    day = {"date": "20200103", "signal_date": "20200102",
           "codes": ["A", "B"], "scores": [2.0, 1.0]}
    result = score_day(day, Candidate("size", size_weight=0.5), {"A": 10.0})
    assert np.isfinite(result["scores"][0])
    assert np.isnan(result["scores"][1])


def test_baseline_only_candidate_preserves_original_ordering():
    day = {"date": "20200103", "signal_date": "20200102",
           "codes": ["A", "B", "C"], "scores": [1.0, 3.0, 2.0]}
    result = score_day(day, Candidate("baseline"))
    assert result["scores"][1] > result["scores"][2] > result["scores"][0]


def test_industry_neutral_rank_uses_only_signal_date_groups():
    day = {"date": "20200103", "signal_date": "20200102",
           "codes": ["A", "B", "C", "D"],
           "scores": [4.0, 3.0, 2.0, 1.0]}
    result = score_day(day, Candidate("neutral", industry_mode="neutral"),
                       industries={"A": "x", "B": "x", "C": "y", "D": "y"})
    # The best name within each industry receives the same neutralized rank,
    # while no missing/static industry value is fabricated.
    assert result["scores"][0] == result["scores"][2]
    assert result["scores"][1] == result["scores"][3]


def test_industry_neutral_excludes_missing_group():
    day = {"date": "20200103", "signal_date": "20200102",
           "codes": ["A", "B"], "scores": [2.0, 1.0]}
    result = score_day(day, Candidate("neutral", industry_mode="neutral"),
                       industries={"A": "x"})
    assert np.isfinite(result["scores"][0])
    assert np.isnan(result["scores"][1])


def test_sector_momentum_assigns_one_rank_to_each_signal_date_industry():
    day = {"date": "20200103", "signal_date": "20200102",
           "codes": ["A", "B", "C", "D"],
           "scores": [1.0, 1.0, 1.0, 1.0]}
    candidate = Candidate("sector", industry_mode="sector_momentum",
                          sector_weight=1.0)
    result = score_day(
        day, candidate,
        industries={"A": "x", "B": "x", "C": "y", "D": "y"},
        sector_signal={"A": 0.2, "B": 0.2, "C": -0.1, "D": -0.1},
    )
    assert result["scores"][0] == result["scores"][1]
    assert result["scores"][2] == result["scores"][3]
    assert result["scores"][0] > result["scores"][2]


def test_inverse_volatility_weights_preserve_codes_and_cap_extremes():
    weights = inverse_volatility_weights(
        {"A": 0.01, "B": 0.02, "C": 0.04, "D": 0.08},
        ["A", "B", "C", "D"],
        blend=1.0,
    )
    assert set(weights) == {"A", "B", "C", "D"}
    assert weights["A"] > weights["D"]
    assert max(weights.values()) / min(weights.values()) <= 16.0


def test_inverse_volatility_blend_zero_is_equal_weighting():
    weights = inverse_volatility_weights(
        {"A": 0.01, "B": 0.08}, ["A", "B"], blend=0.0,
    )
    assert weights == {"A": 1.0, "B": 1.0}
