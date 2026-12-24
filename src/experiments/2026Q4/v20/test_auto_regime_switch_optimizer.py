import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from auto_regime_switch_optimizer import Candidate, score_day


def _cache(root: Path) -> tuple[list[str], dict[str, int]]:
    dates = [f"2021010{i}" for i in range(1, 6)]
    codes = ["A", "B"]
    (root / "close").mkdir()
    (root / "dates.json").write_text(json.dumps(dates), encoding="utf-8")
    series = ([100, 100, 100, 100, 150], [100, 100, 100, 100, 50])
    for index, date in enumerate(dates):
        (root / f"{date}_codes.json").write_text(json.dumps(codes), encoding="utf-8")
        np.save(root / "close" / f"{date}.npy",
                np.asarray([series[0][index], series[1][index]], dtype=float))
    return dates, {date: index for index, date in enumerate(dates)}


def test_state_switches_between_momentum_and_reversal(tmp_path: Path):
    dates, date_index = _cache(tmp_path)
    candidate = Candidate("test", "market_switch", low_vol_weight=0,
                          factor_weight=1, lookback=4, market_return_threshold=0)
    day = {"signal_date": dates[-1], "codes": ["A", "B"], "scores": [0, 0],
           "market_regime": {"return_20": .01, "breadth_20": .6}}
    risk_on = score_day(day, tmp_path, dates, date_index, candidate)["scores"]
    day["market_regime"]["return_20"] = -.01
    risk_off = score_day(day, tmp_path, dates, date_index, candidate)["scores"]
    assert risk_on[0] > risk_on[1]
    assert risk_off[0] < risk_off[1]


def test_future_prices_do_not_change_signal_scores(tmp_path: Path):
    dates, date_index = _cache(tmp_path)
    candidate = Candidate("test", "market_switch", low_vol_weight=0,
                          factor_weight=1, lookback=3)
    day = {"signal_date": dates[3], "codes": ["A", "B"], "scores": [0, 0],
           "market_regime": {"return_20": .01, "breadth_20": .6}}
    before = score_day(day, tmp_path, dates, date_index, candidate)["scores"]
    np.save(tmp_path / "close" / f"{dates[4]}.npy", np.asarray([1, 10000]))
    after = score_day(day, tmp_path, dates, date_index, candidate)["scores"]
    assert after == before
