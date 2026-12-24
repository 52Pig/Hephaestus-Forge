import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from run_inverse_volatility_optimizer import candidate_grid, selection_key, target_checks


def test_grid_keeps_stock_signal_fixed_and_varies_only_sizing():
    rows = candidate_grid()
    assert len(rows) == 10
    assert {row.volatility_lookback for row in rows[1:]} == {20, 60, 120}
    assert {row.inverse_vol_blend for row in rows[1:]} == {0.35, 0.70, 1.0}
    assert all(row.top_k == 10 and row.rebalance_every == 5 for row in rows)


def test_target_checks_are_strict():
    assert all(target_checks({"annualized_return": .301,
                              "max_drawdown": -.119,
                              "sharpe": 1.001}).values())
    assert not any(target_checks({"annualized_return": .30,
                                 "max_drawdown": -.12,
                                 "sharpe": 1.0}).values())


def test_selection_key_prefers_less_target_distance_on_calibration():
    better = {"calibration": {"annualized_return": .20,
                               "max_drawdown": -.15,
                               "sharpe": .8}}
    worse = {"calibration": {"annualized_return": .05,
                              "max_drawdown": -.30,
                              "sharpe": .4}}
    assert selection_key(better) < selection_key(worse)
