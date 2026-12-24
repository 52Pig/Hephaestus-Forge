import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_theme_drawdown_overlay import apply_overlay, exposure_from_prior_drawdown


def test_exposure_uses_monotone_prior_drawdown_rule():
    assert exposure_from_prior_drawdown(-0.02, 0.03, 8.0, 0.25) == 1.0
    assert exposure_from_prior_drawdown(-0.05, 0.03, 8.0, 0.25) == 0.84
    assert exposure_from_prior_drawdown(-0.20, 0.03, 8.0, 0.25) == 0.25


def test_overlay_exposure_for_day_is_based_on_previous_close_only():
    base = np.asarray([-0.10, 0.20, 0.0, 0.0])
    _, exposure = apply_overlay(base, trigger=0.03, sensitivity=8.0, floor=0.25)
    changed_future = base.copy()
    changed_future[2:] = [-0.80, 0.60]
    _, changed_exposure = apply_overlay(
        changed_future, trigger=0.03, sensitivity=8.0, floor=0.25)
    assert np.allclose(exposure[:2], changed_exposure[:2])
    assert exposure[0] == 1.0
    assert exposure[1] < 1.0


def test_overlay_charges_transaction_cost_when_exposure_changes():
    base = np.asarray([-0.10, 0.0, 0.0])
    result, exposure = apply_overlay(base, trigger=0.03, sensitivity=8.0,
                                     floor=0.25, buy_fee=0.0, sell_fee=0.01)
    assert exposure[1] < 1.0
    assert result[1] < 0.0


def test_overlay_does_not_charge_resize_cost_while_cash_or_on_fresh_entry():
    base = np.asarray([-0.10, 0.0, 0.10])
    invested = np.asarray([True, False, True])
    result, exposure = apply_overlay(
        base, trigger=0.03, sensitivity=8.0, floor=0.25,
        buy_fee=0.0, sell_fee=0.01, invested=invested)
    assert exposure[1] < 1.0
    assert result[1] == 0.0
    assert result[2] > 0.0
