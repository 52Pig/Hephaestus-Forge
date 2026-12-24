import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend_kpl_daily_curves import add_execution_costs, combine_sleeves, summarize


def test_static_sleeve_allocation_matches_combined_equity():
    a = np.asarray([0.10, 0.0, -0.10])
    b = np.asarray([0.0, 0.10, 0.0])
    active_a = np.asarray([True, False, True])
    active_b = np.asarray([False, True, False])
    combined, exposure = combine_sleeves(a, active_a, b, active_b, 0.75)
    expected_equity = 0.75 * np.cumprod(1 + a) + 0.25 * np.cumprod(1 + b)
    assert np.allclose(np.cumprod(1 + combined), expected_equity)
    assert np.allclose(exposure, [0.75, 0.25, 0.75])


def test_cost_is_charged_at_both_edges_of_each_invested_segment():
    returns = np.zeros(6)
    active = np.asarray([False, True, True, False, True, False])
    adjusted = add_execution_costs(returns, active, 10.0, cadence=3)
    expected = np.asarray([0.0, -0.001, -0.001, 0.0, -0.002, 0.0])
    assert np.allclose(adjusted, expected)


def test_combination_does_not_select_weights_from_future_returns():
    a = np.asarray([0.01, 0.02, 0.03, 0.04])
    b = np.asarray([0.02, 0.01, -0.01, 0.01])
    active = np.ones(4, dtype=bool)
    first, _ = combine_sleeves(a, active, b, active, 0.75)
    changed = b.copy()
    changed[2:] = [0.9, -0.8]
    second, _ = combine_sleeves(a, active, changed, active, 0.75)
    assert np.allclose(first[:2], second[:2])


def test_summary_keeps_component_entry_counts_explicit():
    result = summarize(np.asarray([0.01, 0.0]), np.asarray([0.75, 0.0]), 3, 2, 4)
    assert result["trades_sleeve_a"] == 3
    assert result["trades_sleeve_b"] == 2
    assert result["sleeve_entries_total"] == 5
    assert result["unique_rebalance_dates"] == 4
    assert result["weighted_invested_day_ratio"] == 0.375
