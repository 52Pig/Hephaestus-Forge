import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from triple_kpl_sleeve_blend import combine_sleeves  # noqa: E402


def _curve(returns, active=None):
    returns = np.asarray(returns, dtype=float)
    if active is None:
        active = np.ones(len(returns), dtype=bool)
    return [str(i) for i in range(len(returns))], returns, np.asarray(active)


def test_three_sleeves_combine_as_fixed_initial_capital_allocations():
    curves = [
        _curve([0.10, 0.0]),
        _curve([0.0, 0.10]),
        _curve([0.0, 0.0]),
    ]
    _, returns, exposure, metrics = combine_sleeves(
        curves, (0.50, 0.25, 0.25), cadence=1)
    equity = np.cumprod(1.0 + returns)
    expected = 0.50 * np.cumprod([1.10, 1.0]) + 0.25 * np.cumprod([1.0, 1.10]) + 0.25
    assert np.allclose(equity, expected)
    assert np.allclose(exposure, 1.0)
    assert metrics["sleeve_entries_total"] == 3
    assert metrics["sleeve_entry_counts"] == [1, 1, 1]
    assert "trades_sleeve_a" not in metrics


def test_three_sleeve_blend_validates_weights_and_calendars():
    curves = [_curve([0.0, 0.0]) for _ in range(3)]
    with pytest.raises(ValueError, match="sum to one"):
        combine_sleeves(curves, (0.5, 0.25, 0.20), cadence=1)
    curves[2] = (["a", "different"], curves[2][1], curves[2][2])
    with pytest.raises(ValueError, match="same daily calendar"):
        combine_sleeves(curves, (1 / 3, 1 / 3, 1 / 3), cadence=1)


def test_three_sleeve_blend_rejects_even_rebalance_cadence():
    curves = [_curve([0.0, 0.0]) for _ in range(3)]
    with pytest.raises(ValueError, match="odd"):
        combine_sleeves(curves, (1 / 3, 1 / 3, 1 / 3), cadence=2)
