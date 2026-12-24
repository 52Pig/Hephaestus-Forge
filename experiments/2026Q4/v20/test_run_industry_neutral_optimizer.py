import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from run_industry_neutral_optimizer import _selection_key, candidate_grid


def test_industry_grid_has_raw_controls_and_neutral_breadths():
    rows = candidate_grid()
    assert len(rows) == 16
    assert any(candidate.industry_mode == "none" for candidate in rows)
    assert any(candidate.industry_mode == "neutral" and candidate.top_k == 10
               for candidate in rows)
    assert any(candidate.industry_mode == "neutral" and candidate.top_k == 20
               for candidate in rows)


def test_selection_key_only_uses_calibration_metrics():
    stronger_calibration = {
        "calibration": {"max_drawdown": -0.20, "sharpe": 0.6,
                        "annualized_return": 0.1},
        "out_of_sample": {"sharpe": -10.0},
    }
    weaker_calibration = {
        "calibration": {"max_drawdown": -0.20, "sharpe": 0.5,
                        "annualized_return": 0.3},
        "out_of_sample": {"sharpe": 10.0},
    }
    assert _selection_key(stronger_calibration) > _selection_key(weaker_calibration)
