import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from run_combined_risk_gate_optimizer import candidate_grid, selection_key, target_checks


def test_combined_risk_grid_is_small_and_past_only():
    rows = candidate_grid()
    assert len(rows) == 9
    assert all(row.exposure_mode == "combined_market_drawdown" for row in rows)
    assert {row.drawdown_trigger_pct for row in rows} == {0.03, 0.06, 0.10}
    assert {row.exposure_sensitivity for row in rows} == {4.0, 8.0, 12.0}
    assert all(row.top_k == 10 and row.rebalance_every == 5 for row in rows)


def test_target_checks_are_strict():
    assert all(target_checks({"annualized_return": .301,
                              "max_drawdown": -.119,
                              "sharpe": 1.001}).values())
    assert not any(target_checks({"annualized_return": .30,
                                 "max_drawdown": -.12,
                                 "sharpe": 1.0}).values())


def test_selection_is_based_on_calibration():
    better = {"calibration": {"annualized_return": .15,
                               "max_drawdown": -.12,
                               "sharpe": .8}}
    worse = {"calibration": {"annualized_return": .05,
                              "max_drawdown": -.25,
                              "sharpe": .4}}
    assert selection_key(better) < selection_key(worse)
