import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from portfolio_constraints import (apply_min_holding_period, cap_target_turnover,
                                   filter_score_changes, select_with_buffer)


def test_buffer_keeps_existing_holding_inside_band():
    assert select_with_buffer(["A", "B", "C", "D"], ["D"], 2, 4) == ["D", "A"]


def test_turnover_cap_scales_target():
    result = cap_target_turnover({"A": 100.0}, {"B": 100.0}, 100.0, 0.5)
    assert result["A"] == pytest.approx(75.0)
    assert result["B"] == pytest.approx(25.0)


def test_minimum_holding_protects_recent_position():
    assert apply_min_holding_period(["A"], {"B": 8}, 10, 5) == ["A", "B"]


def test_score_threshold_filters_small_changes():
    assert filter_score_changes({"A": 0.51, "B": 0.8}, {"A": 0.5, "B": 0.7}, 0.05) == {"B": 0.8}


def test_turnover_cap_returns_stable_key_order():
    result = cap_target_turnover({"B": 50.0, "A": 50.0}, {"C": 50.0}, 100.0, 1.0)
    assert list(result) == ["A", "B", "C"]
