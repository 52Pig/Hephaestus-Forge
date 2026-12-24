import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from run_sector_momentum_optimizer import _selection_key, candidate_grid


def test_sector_grid_has_multiple_horizons_and_weights():
    rows = candidate_grid()
    assert len(rows) == 14
    assert {candidate.sector_weight for candidate in rows} == {0.25, 0.50, 0.75}
    assert {candidate.sector_lookback for candidate in rows} == {20, 60, 120}
    assert all(candidate.industry_mode == "sector_momentum" for candidate in rows)
    assert all(candidate.size_weight + candidate.momentum_weight
               + candidate.sector_weight <= 1.0 for candidate in rows)


def test_sector_selection_does_not_use_oos_metrics():
    first = {"calibration": {"max_drawdown": -0.2, "sharpe": 0.4,
                              "annualized_return": 0.1},
             "out_of_sample": {"sharpe": -3}}
    second = {"calibration": {"max_drawdown": -0.2, "sharpe": 0.3,
                               "annualized_return": 0.2},
              "out_of_sample": {"sharpe": 3}}
    assert _selection_key(first) > _selection_key(second)
