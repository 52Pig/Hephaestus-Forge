import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from run_portfolio_drawdown_gate_optimizer import (
    _selection_key,
    candidate_grid,
    target_checks,
)


def test_grid_uses_fixed_stock_signal_and_small_predeclared_risk_grid():
    rows = candidate_grid()
    assert len(rows) == 9
    assert {row.drawdown_trigger_pct for row in rows} == {0.03, 0.06, 0.10}
    assert {row.exposure_sensitivity for row in rows} == {6.0, 10.0, 16.0}
    assert all(row.exposure_mode == "portfolio_drawdown" for row in rows)
    assert all(row.size_weight + row.momentum_weight + row.sector_weight == 0.75
               for row in rows)


def test_target_checks_are_strict_and_require_every_metric():
    assert all(target_checks({"annualized_return": 0.301,
                              "max_drawdown": -0.119,
                              "sharpe": 1.001}).values())
    assert not any(target_checks({"annualized_return": 0.30,
                                  "max_drawdown": -0.12,
                                  "sharpe": 1.0}).values())


def test_selection_uses_only_calibration_metrics():
    acceptable = {"calibration": {"annualized_return": 0.20,
                                   "max_drawdown": -0.10,
                                   "sharpe": 0.95}}
    poor = {"calibration": {"annualized_return": 0.05,
                             "max_drawdown": -0.25,
                             "sharpe": 0.40}}
    assert _selection_key(acceptable) < _selection_key(poor)
