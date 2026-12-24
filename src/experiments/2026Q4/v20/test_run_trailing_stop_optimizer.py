import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from run_trailing_stop_optimizer import _checks, candidate_grid


def test_stop_grid_is_fixed_and_includes_off_control():
    rows = candidate_grid()
    assert len(rows) == 25
    assert {stop for _, stop in rows} == {None, 0.05, 0.08, 0.10, 0.15}


def test_stop_target_checks_are_strict_and_joint():
    assert all(_checks({"annualized_return": 0.301,
                        "max_drawdown": -0.119,
                        "sharpe": 1.001}).values())
    assert not all(_checks({"annualized_return": 0.301,
                            "max_drawdown": -0.119,
                            "sharpe": 1.0}).values())
