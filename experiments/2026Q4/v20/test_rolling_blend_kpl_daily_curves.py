import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rolling_blend_kpl_daily_curves import (
    _apply_targets,
    select_past_weight,
    simulate_walk_forward,
)


def test_sleeve_weights_drift_between_rebalance_dates():
    returns_a = np.asarray([0.10, 0.0, 0.0])
    returns_b = np.asarray([0.0, 0.10, 0.0])
    active_a = np.ones(3, dtype=bool)
    active_b = np.ones(3, dtype=bool)
    daily, _, target, realized = _apply_targets(
        returns_a, returns_b, active_a, active_b, {0: 0.75, 2: 0.25})
    assert target.tolist() == [0.75, 0.75, 0.25]
    assert realized[0] == pytest.approx(0.75)
    assert realized[1] == pytest.approx(0.825 / 1.075)
    assert daily[0] == pytest.approx(0.075)
    assert daily[1] == pytest.approx(0.25 * 0.10 / 1.075)


def test_capital_reset_starts_a_fresh_period_without_leaking_prior_equity():
    returns_a = np.asarray([0.50, 0.50, 0.10])
    returns_b = np.asarray([0.0, 0.0, 0.0])
    active = np.ones(3, dtype=bool)
    daily, _, _, realized = _apply_targets(
        returns_a, returns_b, active, active, {}, initial_weight=0.50,
        capital_resets={2: 0.25})
    assert daily[2] == pytest.approx(0.025)
    assert realized[2] == pytest.approx(0.25)


def test_future_changes_do_not_affect_prior_targets_or_returns():
    returns_a = np.asarray([0.0, 0.03, 0.02, 0.01, 0.01, -0.02,
                            0.04, 0.03, 0.01, 0.02, 0.01, 0.03])
    returns_b = np.asarray([0.0, 0.01, 0.03, 0.02, 0.02, 0.01,
                            -0.01, 0.05, 0.02, 0.01, 0.03, 0.02])
    active = np.ones(len(returns_a), dtype=bool)
    first = simulate_walk_forward(returns_a, returns_b, active, active,
                                  [0], cadence=3, lookback=3)
    changed_a, changed_b = returns_a.copy(), returns_b.copy()
    changed_a[4:] = [0.8, -0.7, 0.6, -0.5, 0.4, -0.3, 0.2, -0.1]
    changed_b[4:] = [-0.6, 0.7, -0.8, 0.5, -0.4, 0.3, -0.2, 0.1]
    second = simulate_walk_forward(changed_a, changed_b, active, active,
                                   [0], cadence=3, lookback=3)
    assert np.allclose(first[2][:5], second[2][:5])
    assert np.allclose(first[0][:4], second[0][:4])


def test_schedule_restarts_at_each_segment_and_uses_odd_cadence():
    returns = np.zeros(20)
    active = np.ones(20, dtype=bool)
    result = simulate_walk_forward(returns, returns, active, active,
                                   [0, 6, 12], cadence=3, lookback=2)
    assert [row["index"] for row in result[4]] == [1, 4, 7, 10, 13, 16, 19]
    with pytest.raises(ValueError, match="odd"):
        simulate_walk_forward(returns, returns, active, active,
                              [0], cadence=4, lookback=2)


def test_past_weight_uses_neutral_fallback_when_no_candidate_passes_gates():
    returns_a = np.full(9, -0.01)
    returns_b = np.full(9, -0.02)
    active = np.ones(9, dtype=bool)
    weight, diagnostics = select_past_weight(
        returns_a, returns_b, active, active, min_history=9)
    assert weight == 0.5
    assert diagnostics["fallback"] is True
