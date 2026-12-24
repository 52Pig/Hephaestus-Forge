import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from run_point_in_time_factor_grid import candidate_grid, _selection_key


def test_grid_contains_declared_factor_and_concentration_axes():
    rows = candidate_grid()
    assert len(rows) == 27
    assert any(candidate.momentum_lookback == 252 for candidate in rows)
    assert {candidate.top_k for candidate in rows} >= {5, 10, 20, 30}
    assert all(candidate.size_weight + candidate.momentum_weight <= 1.0 + 1e-12
               for candidate in rows)


def test_selection_key_uses_calibration_only():
    low_risk = {"calibration": {"annualized_return": 0.1,
                                 "sharpe": 0.5,
                                 "max_drawdown": -0.2},
                "out_of_sample": {"sharpe": 99}}
    high_sharpe = {"calibration": {"annualized_return": 0.2,
                                    "sharpe": 0.6,
                                    "max_drawdown": -0.2},
                   "out_of_sample": {"sharpe": -99}}
    assert _selection_key(high_sharpe) > _selection_key(low_risk)
