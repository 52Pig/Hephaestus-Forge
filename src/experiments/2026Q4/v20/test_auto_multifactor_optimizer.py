import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from auto_multifactor_optimizer import Candidate, score_day, trailing_return


def _make_cache(root: Path, dates: list[str], closes: list[list[float]]) -> Path:
    (root / "close").mkdir(parents=True)
    (root / "dates.json").write_text(json.dumps(dates), encoding="utf-8")
    for date, values in zip(dates, closes):
        (root / f"{date}_codes.json").write_text(json.dumps(["A", "B"]), encoding="utf-8")
        np.save(root / "close" / f"{date}.npy", np.asarray(values, dtype=float))
    return root


def test_trailing_return_uses_signal_date_or_older_only(tmp_path: Path):
    dates = [f"2020010{i}" for i in range(1, 8)]
    _make_cache(tmp_path, dates, [[10, 10], [11, 9], [12, 8], [13, 7],
                                 [14, 6], [15, 5], [1000, 1]])
    values = trailing_return(tmp_path, dates, 5, ["A", "B"], 4, 1)
    assert values["A"] == pytest.approx(14 / 11 - 1)
    assert values["B"] == pytest.approx(6 / 9 - 1)


def test_future_price_changes_cannot_change_signal_scores(tmp_path: Path):
    dates = [f"2020020{i}" for i in range(1, 8)]
    _make_cache(tmp_path, dates, [[10, 10], [11, 9], [12, 8], [13, 7],
                                 [14, 6], [15, 5], [16, 4]])
    date_index = {date: index for index, date in enumerate(dates)}
    day = {"signal_date": dates[5], "codes": ["A", "B"],
           "scores": [1.0, 0.0]}
    candidate = Candidate("test", .5, .5, momentum_lookback=4,
                          momentum_skip=1)
    before = score_day(day, tmp_path, date_index, candidate)["scores"]
    np.save(tmp_path / "close" / f"{dates[6]}.npy", np.asarray([1.0, 10000.0]))
    after = score_day(day, tmp_path, date_index, candidate)["scores"]
    assert after == before


def test_zero_factor_weights_are_rejected(tmp_path: Path):
    dates = [f"2020030{i}" for i in range(1, 4)]
    _make_cache(tmp_path, dates, [[10, 10], [11, 9], [12, 8]])
    day = {"signal_date": dates[1], "codes": ["A", "B"], "scores": [1.0, 0.0]}
    with pytest.raises(ValueError, match="factor weights"):
        score_day(day, tmp_path, {date: index for index, date in enumerate(dates)},
                  Candidate("empty", low_vol_weight=0.0))
