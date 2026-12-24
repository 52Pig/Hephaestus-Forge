import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from run_momentum_quality_sweep import combine_scores, momentum_returns, select_variant


def test_skip_month_momentum_uses_only_signal_date_and_older_prices(tmp_path):
    (tmp_path / "close").mkdir()
    dates = ["20200101", "20200102", "20200103", "20200104", "20200105"]
    (tmp_path / "dates.json").write_text(json.dumps(dates), encoding="utf-8")
    closes = [[10.0], [11.0], [12.0], [13.0], [999.0]]
    for date, close in zip(dates, closes):
        (tmp_path / f"{date}_codes.json").write_text(json.dumps(["A"]), encoding="utf-8")
        np.save(tmp_path / "close" / f"{date}.npy", np.asarray(close))

    result = momentum_returns(tmp_path, dates, signal_index=3, codes=["A"],
                              lookback=3, skip_recent=1)

    assert result["A"] == pytest.approx(12.0 / 10.0 - 1.0)


def test_composite_score_and_positive_trend_filter():
    codes = ["A", "B", "C"]
    scores = combine_scores(codes, [0.9, 0.5, 0.1],
                            {"A": -0.1, "B": 0.2, "C": 0.1},
                            momentum_weight=0.6, positive_trend_only=True)

    assert np.isnan(scores[0])
    assert scores[1] > scores[2]


def test_variant_selection_obeys_drawdown_constraint():
    selected = select_variant({
        "deep_drawdown": {"sharpe": 1.5, "max_drawdown": -0.30},
        "stable": {"sharpe": 0.4, "max_drawdown": -0.20},
    })
    assert selected == "stable"
