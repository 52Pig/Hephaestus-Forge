import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from constrained_backtest import market_exposure_scale
from constrained_backtest import run_detailed
from execution_simulator import Bar


def test_defensive_overlay_reduces_exposure_in_bear_regime():
    scale = market_exposure_scale({"return_20": -0.10, "breadth_20": 0.30}, "defensive")
    assert scale == pytest.approx(0.52)
    assert scale < 1.0


def test_defensive_overlay_accepts_aggressive_cash_floor():
    scale = market_exposure_scale(
        {"return_20": -0.10, "breadth_20": 0.30},
        "defensive", floor=0.05, sensitivity=10.0,
    )
    assert scale == pytest.approx(0.05)


def test_daily_defensive_mode_uses_same_past_only_scale():
    scale = market_exposure_scale(
        {"return_20": -0.10, "breadth_20": 0.30},
        "daily_defensive", floor=0.05, sensitivity=10.0,
    )
    assert scale == pytest.approx(0.05)


def test_portfolio_drawdown_guard_uses_previous_close_only():
    scale = market_exposure_scale(
        {"portfolio_drawdown": -0.10},
        "portfolio_drawdown", floor=0.20, sensitivity=4.0,
    )
    assert scale == pytest.approx(0.60)


def test_portfolio_drawdown_guard_ignores_missing_or_non_drawdown_state():
    assert market_exposure_scale({}, "portfolio_drawdown") == 1.0
    assert market_exposure_scale({"portfolio_drawdown": 0.01}, "portfolio_drawdown") == 1.0


def test_combined_guard_uses_the_more_conservative_past_only_scale():
    market = {"return_20": -0.10, "breadth_20": 0.30,
              "portfolio_drawdown": -0.10}
    combined = market_exposure_scale(market, "combined_market_drawdown",
                                     floor=0.20, sensitivity=4.0)
    assert combined == pytest.approx(0.52)


def test_portfolio_drawdown_guard_reduces_at_next_open_from_prior_close():
    days = [
        {"date": "20200102", "codes": ["A"], "scores": [1.0],
         "bars": {"A": Bar(close=10, open=10, high=10, low=10,
                             volume=10_000_000, amount=100_000_000)}},
        {"date": "20200103", "codes": ["A"], "scores": [1.0],
         "bars": {"A": Bar(close=8.2, open=10, high=10, low=8.2,
                             volume=10_000_000, amount=100_000_000)}},
        {"date": "20200106", "codes": ["A"], "scores": [1.0],
         "bars": {"A": Bar(close=8.2, open=8.2, high=8.2, low=8.2,
                             volume=10_000_000, amount=100_000_000)}},
    ]
    result = run_detailed(
        days, initial_cash=100_000, top_k=1, max_turnover=1.0,
        keep_rank=1, minimum_days=0, rebalance_every=100,
        exposure_mode="portfolio_drawdown", exposure_floor=0.05,
        exposure_sensitivity=4.0, drawdown_trigger_pct=0.05,
    )
    assert result["daily"][1]["exposure_scale"] == pytest.approx(1.0)
    assert result["daily"][2]["exposure_scale"] < 0.5
    assert result["daily"][2]["portfolio_drawdown"] < -0.15


def test_walk_forward_drawdown_guard_uses_previous_close_only():
    settings = {
        "top_k": 1, "keep_rank": 1, "rebalance_every": 100,
        "exposure_mode": "portfolio_drawdown", "exposure_floor": 0.05,
        "exposure_sensitivity": 4.0, "drawdown_trigger_pct": 0.05,
    }
    days = [
        {"date": "20200102", "codes": ["A"], "scores": [1.0],
         "portfolio_settings": settings,
         "bars": {"A": Bar(close=10, open=10, high=10, low=10,
                             volume=10_000_000, amount=100_000_000)}},
        {"date": "20200103", "codes": ["A"], "scores": [1.0],
         "portfolio_settings": settings,
         "bars": {"A": Bar(close=8.2, open=10, high=10, low=8.2,
                             volume=10_000_000, amount=100_000_000)}},
        {"date": "20200106", "codes": ["A"], "scores": [1.0],
         "portfolio_settings": settings,
         "bars": {"A": Bar(close=8.2, open=8.2, high=8.2, low=8.2,
                             volume=10_000_000, amount=100_000_000)}},
    ]
    result = run_detailed(
        days, initial_cash=100_000, top_k=1, max_turnover=1.0,
        keep_rank=1, minimum_days=0, rebalance_every=100,
    )
    assert result["daily"][1]["exposure_scale"] == pytest.approx(1.0)
    assert result["daily"][2]["exposure_scale"] < 0.5
    assert result["summary"]["portfolio_drawdown_guard"] is True


def test_missing_regime_keeps_full_exposure():
    assert market_exposure_scale({}, "defensive") == 1.0


def test_invalid_overlay_mode_fails_fast():
    with pytest.raises(ValueError):
        market_exposure_scale({}, "future_data")


def test_stale_position_is_haircut_after_configured_sessions():
    days = [{"date": "20200102", "codes": ["A"], "scores": [1.0],
             "bars": {"A": Bar(close=10, open=10, high=10, low=10,
                                 volume=10_000_000, amount=100_000_000)}}]
    days.extend({"date": f"2020010{day}", "codes": [], "scores": [], "bars": {}}
                for day in (3, 6, 7))
    result = run_detailed(days, initial_cash=100_000, top_k=1, max_turnover=1.0,
                          keep_rank=1, minimum_days=0, stale_mark_haircut_days=2)
    assert result["daily"][1]["positions_value"] > 0
    assert result["daily"][2]["positions_value"] == 0
    assert result["daily"][2]["stale_mark_haircut_value"] > 0
    assert result["summary"]["max_stale_mark_age_days"] == 3


def test_stale_mark_haircut_threshold_must_be_positive():
    with pytest.raises(ValueError, match="stale_mark_haircut_days"):
        run_detailed([], initial_cash=100_000, top_k=1, max_turnover=1.0,
                     keep_rank=1, stale_mark_haircut_days=0)


def test_unbuyable_execution_bar_does_not_consume_a_selection_slot():
    day = {"date": "20200102", "codes": ["A", "B"], "scores": [2.0, 1.0],
           "bars": {
               "A": Bar(close=10, open=10, high=10, low=10, volume=0, amount=0,
                        suspended=True),
               "B": Bar(close=10, open=10, high=10, low=10, volume=10_000_000,
                        amount=100_000_000),
           }}
    result = run_detailed([day], initial_cash=100_000, top_k=1, max_turnover=1.0,
                          keep_rank=1, minimum_days=0)
    assert "B" in result["daily"][0]["positions"]
    assert "A" not in result["daily"][0]["positions"]


def test_walk_forward_portfolio_settings_override_default_shape():
    bars = {
        code: Bar(close=10, open=10, high=10, low=10,
                  volume=10_000_000, amount=100_000_000)
        for code in ("A", "B")
    }
    day = {
        "date": "20200102", "codes": ["A", "B"], "scores": [2.0, 1.0],
        "bars": bars,
        "portfolio_settings": {
            "top_k": 1, "keep_rank": 1, "rebalance_every": 1,
        },
    }
    result = run_detailed([day], initial_cash=100_000, top_k=2,
                          max_turnover=1.0, keep_rank=2, minimum_days=0)
    assert set(result["daily"][0]["positions"]) == {"A"}
    assert result["daily"][0]["portfolio_settings"] == {
        "top_k": 1, "keep_rank": 1, "rebalance_every": 1,
        "exposure_mode": "none", "exposure_floor": 0.35,
        "exposure_sensitivity": 4.0, "drawdown_trigger_pct": 0.0,
    }


def test_opening_buyability_does_not_consult_same_day_close():
    day = {"date": "20200102", "codes": ["A"], "scores": [1.0],
           "bars": {"A": Bar(close=0, open=10, high=10, low=10,
                               volume=10_000_000, amount=100_000_000)}}
    result = run_detailed([day], initial_cash=100_000, top_k=1,
                          max_turnover=1.0, keep_rank=1, minimum_days=0)
    assert "A" in result["daily"][0]["positions"]


def test_trailing_stop_uses_previous_close_and_sells_at_next_open():
    days = [
        {"date": "20200102", "codes": ["A"], "scores": [1.0],
         "bars": {"A": Bar(close=10, open=10, high=10, low=10,
                             volume=10_000_000, amount=100_000_000)}},
        {"date": "20200103", "codes": ["A"], "scores": [1.0],
         "bars": {"A": Bar(close=8, open=8, high=8, low=8,
                             volume=10_000_000, amount=100_000_000)}},
        {"date": "20200106", "codes": ["A"], "scores": [1.0],
         "bars": {"A": Bar(close=8, open=8, high=8, low=8,
                             volume=10_000_000, amount=100_000_000)}},
    ]
    result = run_detailed(days, initial_cash=100_000, top_k=1, max_turnover=1.0,
                          keep_rank=1, minimum_days=0, trailing_stop_pct=0.10)
    assert result["daily"][0]["positions_value"] > 0
    assert result["daily"][1]["positions_value"] > 0
    assert result["daily"][2]["positions_value"] == 0
    assert result["summary"]["trailing_stop_pct"] == 0.10


def test_trailing_stop_threshold_must_be_between_zero_and_one():
    with pytest.raises(ValueError, match="trailing_stop_pct"):
        run_detailed([], initial_cash=100_000, top_k=1, max_turnover=1.0,
                     keep_rank=1, trailing_stop_pct=1.0)
