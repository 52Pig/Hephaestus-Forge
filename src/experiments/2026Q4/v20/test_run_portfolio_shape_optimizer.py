import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from run_portfolio_shape_optimizer import _selection_key, candidate_grid


def test_portfolio_grid_covers_breadth_and_rebalance_shapes():
    rows = candidate_grid()
    assert len(rows) == 27
    assert {candidate.top_k for candidate in rows} == {5, 10, 20}
    assert {candidate.rebalance_every for candidate in rows} == {5, 10, 20}
    assert all(candidate.size_weight + candidate.momentum_weight
               + candidate.sector_weight <= 1 for candidate in rows)


def test_calibration_selection_uses_all_target_constraints():
    near_target = {"calibration": {"annualized_return": 0.25,
                                   "max_drawdown": -0.15,
                                   "sharpe": 0.9}}
    far_target = {"calibration": {"annualized_return": 0.10,
                                  "max_drawdown": -0.40,
                                  "sharpe": 0.3}}
    assert _selection_key(near_target) < _selection_key(far_target)
