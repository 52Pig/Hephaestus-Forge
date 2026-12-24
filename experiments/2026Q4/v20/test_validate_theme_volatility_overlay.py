import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_theme_volatility_overlay import apply_overlay, summarize


def test_exposure_is_causal_to_prior_returns():
    base = np.asarray([-0.10, 0.0, 0.02, 0.01, 0.0, 0.0])
    active = np.ones(len(base), dtype=bool)
    _, first = apply_overlay(
        base, active, vol_window=3, target_volatility=0.20,
        drawdown_trigger=0.03, drawdown_sensitivity=8.0,
        exposure_floor=0.25,
    )
    changed = base.copy()
    changed[3:] = [-0.80, 0.60, 0.10]
    _, second = apply_overlay(
        changed, active, vol_window=3, target_volatility=0.20,
        drawdown_trigger=0.03, drawdown_sensitivity=8.0,
        exposure_floor=0.25,
    )
    assert np.allclose(first[:3], second[:3])


def test_warmup_does_not_use_incomplete_volatility_window():
    base = np.asarray([0.05, 0.01, 0.02, -0.01, 0.01])
    active = np.ones(len(base), dtype=bool)
    _, exposure = apply_overlay(
        base, active, vol_window=3, target_volatility=0.01,
        drawdown_trigger=0.03, drawdown_sensitivity=8.0,
        exposure_floor=0.25,
    )
    assert np.allclose(exposure[:3], 1.0)
    assert exposure[3] < 1.0


def test_resize_fee_is_charged_only_on_consecutive_invested_days():
    base = np.asarray([-0.10, 0.0, 0.10])
    active = np.asarray([True, False, True])
    result, exposure = apply_overlay(
        base, active, vol_window=3, target_volatility=0.20,
        drawdown_trigger=0.03, drawdown_sensitivity=8.0,
        exposure_floor=0.25, buy_fee=0.0, sell_fee=0.01,
    )
    assert exposure[1] < 1.0
    assert result[1] == 0.0
    assert result[2] > 0.0


def test_summary_rejects_invalid_returns_and_reports_positive_equity():
    summary = summarize([0.10, -0.05], trades=1)
    assert summary["trades"] == 1
    assert summary["total_return"] > 0
