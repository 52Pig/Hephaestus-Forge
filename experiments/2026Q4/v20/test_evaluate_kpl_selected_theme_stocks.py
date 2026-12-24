import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_kpl_selected_theme_stocks import (
    _net_daily_path, _net_return, _portfolio_summary, _stock_history,
    load_master_calendar, union_supplement_price_dates,
)


def test_master_calendar_defaults_to_market_index_and_unions_extra_files(tmp_path):
    price_dir = tmp_path / "prices"
    price_dir.mkdir()
    index_path = price_dir / "000001.csv"
    pd.DataFrame({"date": ["2025-01-02", "2025-01-03"]}).to_csv(
        index_path, index=False)

    assert load_master_calendar(None, price_dir) == ["20250102", "20250103"]

    extra = tmp_path / "extra.csv"
    pd.DataFrame({"date": ["2025-01-03", "2025-01-06"]}).to_csv(
        extra, index=False)
    assert load_master_calendar([index_path, extra], price_dir) == [
        "20250102", "20250103", "20250106",
    ]

    manifest = tmp_path / "api_manifest.csv"
    pd.DataFrame({
        "date": ["2025-01-06", "2025-01-07"],
        "status": ["ok", "no_data"],
    }).to_csv(manifest, index=False)
    assert load_master_calendar([index_path, manifest], price_dir) == [
        "20250102", "20250103", "20250106",
    ]


def test_supplement_price_dates_extend_truncated_index_calendar(tmp_path):
    base = ["20250515", "20250516"]
    supplement = tmp_path / "supplement"
    bars = supplement / "bars"
    bars.mkdir(parents=True)
    pd.DataFrame({"date": ["2025-05-19", "2025-05-20"]}).to_csv(
        bars / "000002.csv", index=False)

    assert union_supplement_price_dates(base, [supplement]) == [
        "20250515", "20250516", "20250519", "20250520",
    ]


def test_stock_features_at_signal_date_ignore_future_price_changes(tmp_path):
    dates = pd.bdate_range("2024-01-01", periods=100).strftime("%Y%m%d")
    close = 20.0 * np.cumprod(1.0 + np.linspace(-0.002, 0.003, len(dates)))
    open_ = close * 0.999
    amount = np.full(len(dates), 20_000_000.0)
    frame = pd.DataFrame({
        "date": pd.to_datetime(dates).strftime("%Y-%m-%d"),
        "open": open_, "close": close, "amount": amount,
        "adj_factor": 1.0,
    })
    path = tmp_path / "000001.csv"
    frame.to_csv(path, index=False)
    original = _stock_history(path, dates)

    changed = frame.copy()
    changed.loc[80:, ["open", "close", "amount"]] *= 1.75
    changed.to_csv(path, index=False)
    modified = _stock_history(path, dates)

    for feature in ("momentum20", "momentum60_skip5", "volatility20", "liquidity20"):
        assert np.isclose(original[feature][79], modified[feature][79], equal_nan=True)


def test_forward_return_uses_next_open_and_horizon_close_with_fees():
    history = {
        "open": np.asarray([10.0, 11.0, 12.0, 13.0, 14.0, 15.0]),
        "close": np.asarray([10.0, 11.0, 12.0, 13.0, 14.0, 16.0]),
        "ret": np.asarray([np.nan, 0.01, 0.02, 0.02, 0.03, 0.1]),
    }
    result = _net_return(history, signal_idx=0, horizon=5,
                         buy_fee=0.00031, sell_fee=0.00081)
    expected = (16.0 / 11.0) * (1 - 0.00031) * (1 - 0.00081) - 1
    assert np.isclose(result, expected)


def test_forward_return_rejects_untradeable_entry_gap():
    history = {
        "open": np.asarray([10.0, 20.0, 20.0]),
        "close": np.asarray([10.0, 20.0, 20.0]),
        "ret": np.asarray([np.nan, 0.1, 0.0]),
    }
    assert _net_return(history, 0, 2, 0.0, 0.0) is None


def test_daily_path_compounds_to_forward_return():
    history = {
        "open": np.asarray([10.0, 11.0, 12.0, 13.0, 14.0, 15.0]),
        "close": np.asarray([10.0, 11.0, 12.0, 13.0, 14.0, 16.0]),
        "ret": np.asarray([np.nan, 0.01, 0.02, 0.02, 0.03, 0.1]),
    }
    path = _net_daily_path(history, 0, 5, 0.00031, 0.00081)
    total = float(np.prod(1.0 + path) - 1.0)
    expected = _net_return(history, 0, 5, 0.00031, 0.00081)
    assert np.isclose(total, expected)


def test_stop_loss_uses_low_and_gap_down_open_as_execution_price():
    history = {
        "open": np.asarray([100.0, 100.0, 97.0, 100.0, 102.0, 103.0]),
        "close": np.asarray([100.0, 102.0, 95.0, 101.0, 102.0, 104.0]),
        "low": np.asarray([100.0, 100.0, 94.0, 99.0, 101.0, 102.0]),
        "ret": np.asarray([np.nan, 0.02, -0.0686, 0.063, 0.01, 0.02]),
    }
    path = _net_daily_path(history, 0, 5, 0.00031, 0.00081, stop_loss=0.05)
    assert len(path) == 2
    assert np.isclose(np.prod(1.0 + path), 0.95 * (1.0 - 0.00031) * (1.0 - 0.00081))

    history["open"][2] = 90.0
    gap_path = _net_daily_path(history, 0, 5, 0.00031, 0.00081, stop_loss=0.05)
    assert len(gap_path) == 2
    assert np.isclose(np.prod(1.0 + gap_path), 0.9 * (1.0 - 0.00031) * (1.0 - 0.00081))


def test_portfolio_summary_reports_drawdown_and_sharpe():
    result = _portfolio_summary(
        np.asarray([0.1, -0.05, 0.02]),
        np.asarray([True, True, False]),
        [0.064],
        sessions_per_year=3,
    )
    assert result["total_return"] > 0
    assert result["max_drawdown_daily"] < 0
    assert np.isfinite(result["sharpe_daily"])


