import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from walk_forward_benchmark import select_top_k


def test_selects_best_sharpe_within_drawdown_limit():
    calibration = {
        5: {"sharpe": 0.7, "max_drawdown": -0.12},
        10: {"sharpe": 1.0, "max_drawdown": -0.26},
        20: {"sharpe": 0.8, "max_drawdown": -0.20},
    }
    assert select_top_k(calibration) == 20


def test_selection_tie_prefers_smaller_top_k():
    calibration = {
        5: {"sharpe": 0.8, "max_drawdown": -0.10},
        10: {"sharpe": 0.8, "max_drawdown": -0.10},
    }
    assert select_top_k(calibration) == 5


def test_if_no_candidate_meets_drawdown_limit_choose_shallowest():
    calibration = {
        5: {"sharpe": -0.2, "max_drawdown": -0.40},
        10: {"sharpe": 0.1, "max_drawdown": -0.30},
    }
    assert select_top_k(calibration) == 10
