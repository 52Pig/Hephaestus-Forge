import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from historical_industry_proxy_backtest import metrics, run, snapshot_coverage


def test_industry_proxy_only_earns_returns_after_signal_close():
    dates = pd.date_range("2020-01-01", periods=18, freq="B")
    prices = {
        "000001": pd.Series([100 + i for i in range(len(dates))], index=dates),
        "000002": pd.Series([100 + 2 * i for i in range(len(dates))], index=dates),
    }
    membership = {"000001": "A", "000002": "A"}
    frame, picks = run(prices, {dates[0]: membership}, 2, 3, 3, 1, 1, 0.0)
    first_signal = pd.Timestamp(picks[0]["signal_date"])
    first_invested = frame.index[frame.members > 0][0]
    assert first_invested > first_signal
    assert frame.loc[frame.index <= first_signal, "net_return"].eq(0).all()


def test_annual_metrics_rebase_equity_and_drawdown():
    dates = pd.date_range("2020-01-01", periods=3, freq="B")
    data = pd.DataFrame({"net_return": [0.10, -0.20, 0.10],
                         "gross_return": [0.10, -0.20, 0.10],
                         "members": [2, 2, 2]}, index=dates)
    summary = metrics(data)
    assert abs(summary["total_return"] - (1.1 * 0.8 * 1.1 - 1)) < 1e-12
    assert abs(summary["max_drawdown"] - (0.88 / 1.1 - 1)) < 1e-12


def test_snapshot_coverage_counts_only_industry_members(tmp_path):
    year_dir = tmp_path / "2017"
    year_dir.mkdir()
    (year_dir / "metadata_20170103.jsonl").write_text(
        '{"code":"000001","industry":"A"}\n'
        '{"code":"000002","industry":""}\n', encoding="utf-8")
    prices = tmp_path / "prices"
    prices.mkdir()
    (prices / "000001.csv").write_text("date,close\n2020-01-01,1\n", encoding="utf-8")
    report = snapshot_coverage(tmp_path, prices)
    assert report == [{"year": 2017, "snapshot_files": 1, "snapshot_codes": 2,
                       "industry_codes": 1, "downloaded_industry_codes": 1,
                       "industry_member_coverage": 1.0}]


def test_portfolio_weights_remain_fully_invested_after_member_snapshot_change():
    dates = pd.date_range("2020-01-01", periods=30, freq="B")
    prices = {
        "000001": pd.Series([100 + i for i in range(30)], index=dates),
        "000002": pd.Series([100 + 2 * i for i in range(30)], index=dates),
    }
    snapshots = {
        dates[0]: {"000001": "A", "000002": "A"},
        dates[12]: {"000002": "A"},
    }
    frame, _ = run(prices, snapshots, 1, 3, 3, 1, 1, 0.0)
    assert frame.loc[frame.members > 0, "members"].min() >= 1
    assert frame.loc[frame.members > 0, "net_return"].notna().all()
