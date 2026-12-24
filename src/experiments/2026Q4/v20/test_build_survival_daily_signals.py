from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_survival_daily_signals import build_daily_signals


def test_daily_signals_choose_highest_probability_without_using_label():
    scores = pd.DataFrame([
        {"date": "20260105", "theme_code": "801002", "horizon": 5,
         "survival_probability": 0.8, "label": 0},
        {"date": "20260105", "theme_code": "801001", "horizon": 5,
         "survival_probability": 0.7, "label": 1},
        {"date": "20260105", "theme_code": "801003", "horizon": 3,
         "survival_probability": 0.99, "label": 1},
        {"date": "20260106", "theme_code": "801004", "horizon": 5,
         "survival_probability": 0.6, "label": 0},
    ])

    candidates, daily = build_daily_signals(scores, horizon=5)

    assert len(candidates) == 3
    assert daily[["date", "theme"]].to_dict("records") == [
        {"date": "20260105", "theme": "801002"},
        {"date": "20260106", "theme": "801004"},
    ]


def test_daily_signals_have_stable_tie_break_and_reject_duplicate_candidates():
    tie = pd.DataFrame([
        {"date": "2026-01-05", "theme_code": "801002", "horizon": 5,
         "model_probability": 0.5},
        {"date": "20260105", "theme_code": "801001", "horizon": 5,
         "model_probability": 0.5},
    ])
    _, daily = build_daily_signals(tie, horizon=5)
    assert daily.iloc[0].theme == "801001"

    duplicate = pd.concat([tie, tie.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate date/theme"):
        build_daily_signals(duplicate, horizon=5)


@pytest.mark.parametrize("horizon", [0, -1, 2, 4])
def test_daily_signals_reject_nonpositive_or_even_horizons(horizon):
    with pytest.raises(ValueError, match="positive odd"):
        build_daily_signals(pd.DataFrame(), horizon=horizon)
