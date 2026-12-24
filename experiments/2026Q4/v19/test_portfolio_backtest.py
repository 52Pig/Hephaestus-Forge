from execution_simulator import Bar
from portfolio_backtest import run_backtest, save_report, summarize


def test_portfolio_backtest_tracks_value_and_rejections():
    days = [
        {"date": "20250102", "codes": ["A", "B"], "scores": [2.0, 1.0],
         "bars": {"A": Bar(10, 10, 10, 10, 10000, 100000),
                  "B": Bar(10, 10, 10, 10, 10000, 100000)}},
        {"date": "20250103", "codes": ["A", "B"], "scores": [2.0, 1.0],
         "bars": {"A": Bar(11, 11, 11, 11, 10000, 110000, limit_up=11, sell_queue_empty=True),
                  "B": Bar(9, 9, 9, 9, 10000, 90000)}},
    ]
    results = run_backtest(days, initial_cash=100_000, top_k=1, participation=0.1)
    report = summarize(results)
    assert report["days"] == 2
    assert report["total_filled"] >= 1
    assert "total_return" in report
    assert report["yearly_returns"]
    assert report["monthly_returns"]


def test_save_report_writes_equity_curve_and_png(tmp_path):
    days = [
        {"date": "20250102", "codes": ["A"], "scores": [1.0],
         "bars": {"A": Bar(10, 10, 11, 10, 10000, 110000)}},
        {"date": "20250103", "codes": ["A"], "scores": [1.0],
         "bars": {"A": Bar(11, 11, 11, 10, 10000, 100000)}},
    ]
    report = tmp_path / "report.json"
    save_report(run_backtest(days, 100_000, 1, 1.0), report)
    assert report.exists()
    assert report.with_name("report_equity_curve.csv").exists()
    assert report.with_name("report_equity_curve.png").exists()
    assert report.with_name("report_period_returns.csv").exists()
    assert report.with_name("report_yearly_returns.csv").exists()
    assert report.with_name("report_monthly_returns.csv").exists()
    assert report.with_name("report_period_returns.png").exists()
