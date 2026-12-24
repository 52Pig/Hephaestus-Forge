import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rolling_topk_audit import run_rolling


def test_rolling_report_uses_expanding_protocol(tmp_path, monkeypatch):
    # The protocol is tested without replaying large feeds.
    monkeypatch.setattr("rolling_topk_audit.execution_paths", lambda *_: [])
    monkeypatch.setattr("rolling_topk_audit.run_candidate", lambda *_args, **_kwargs: {
        "sharpe": 0.1, "max_drawdown": -0.1, "total_return": 0.01,
        "annualized_return": 0.01, "rejection_rate": 0.0,
        "yearly_returns": {"2021": 0.01},
    })
    report = run_rolling(tmp_path, tmp_path / "out", 2021, 2021)
    assert report["protocol"]["window"].startswith("expanding")
    assert report["years"][0]["selected_top_k"] in (5, 10, 20, 30)
