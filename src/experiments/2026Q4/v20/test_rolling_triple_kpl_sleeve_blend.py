import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rolling_triple_kpl_sleeve_blend import (  # noqa: E402
    _apply_targets,
    select_past_weights,
    simulate_walk_forward,
)


def test_capital_weights_drift_until_the_next_scheduled_target():
    returns = np.asarray([[0.10, 0.0, 0.0],
                          [0.10, 0.0, 0.0],
                          [0.0, 0.0, 0.0]])
    active = np.ones_like(returns, dtype=bool)
    daily, _, targets, realized = _apply_targets(
        returns, active, {0: (0.5, 0.25, 0.25),
                          2: (0.25, 0.50, 0.25)},
        initial_weights=(1 / 3, 1 / 3, 1 / 3))
    assert daily[0] == pytest.approx(0.05)
    assert realized[1, 0] > realized[0, 0]
    assert targets[2].tolist() == pytest.approx([0.25, 0.50, 0.25])
    assert realized[2].tolist() == pytest.approx([0.25, 0.50, 0.25])


def test_reallocation_cost_charges_both_sides_of_sleeve_weight_turnover():
    returns = np.zeros((2, 3))
    active = np.ones_like(returns, dtype=bool)
    daily, _, _, _ = _apply_targets(
        returns, active, {1: (0.25, 0.50, 0.25)},
        initial_weights=(0.50, 0.25, 0.25), transfer_cost_bps=100)
    assert daily[0] == pytest.approx(0.0)
    assert daily[1] == pytest.approx(-0.005)


def test_walk_forward_weights_use_only_prior_completed_returns():
    returns = np.asarray([
        [0.00, 0.01, 0.00], [0.01, 0.00, 0.00], [-0.01, 0.02, 0.00],
        [0.02, 0.00, 0.01], [0.00, 0.01, -0.01], [0.01, 0.00, 0.00],
        [0.00, 0.02, 0.00], [-0.01, 0.00, 0.01], [0.02, 0.00, 0.00],
        [0.00, 0.01, 0.01], [0.01, 0.00, 0.00], [0.00, -0.01, 0.02],
    ])
    active = np.ones_like(returns, dtype=bool)
    first = simulate_walk_forward(returns, active, [0], cadence=3, lookback=3)
    changed = returns.copy()
    changed[7:] = np.asarray([[0.8, -0.4, 0.3], [-0.7, 0.6, -0.5],
                              [0.5, -0.8, 0.4], [-0.6, 0.7, -0.3],
                              [0.9, -0.2, 0.1]])
    second = simulate_walk_forward(changed, active, [0], cadence=3, lookback=3)
    assert np.allclose(first[2][:7], second[2][:7])
    assert np.allclose(first[0][:7], second[0][:7])


def test_dynamic_triple_blend_rejects_even_cadence_and_bad_weights():
    returns = np.zeros((9, 3))
    active = np.ones_like(returns, dtype=bool)
    with pytest.raises(ValueError, match="odd"):
        simulate_walk_forward(returns, active, [0], cadence=2, lookback=3)
    with pytest.raises(ValueError, match="sum to one"):
        _apply_targets(returns, active, {}, initial_weights=(0.5, 0.3, 0.3))


def test_weight_selection_falls_back_when_all_trailing_candidates_fail():
    returns = np.column_stack([np.full(15, -0.02),
                               np.full(15, -0.03),
                               np.full(15, -0.04)])
    active = np.ones_like(returns, dtype=bool)
    weights, diagnostics = select_past_weights(
        returns, active, min_history=9, cadence=3)
    assert weights == pytest.approx((1 / 3, 1 / 3, 1 / 3))
    assert diagnostics["fallback"] is True
