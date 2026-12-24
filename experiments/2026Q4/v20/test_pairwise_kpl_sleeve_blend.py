import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pairwise_kpl_sleeve_blend import (  # noqa: E402
    _passes_target,
    select_calibration_candidate,
)


def _row(name, drawdown, sharpe, annualized, weight=0.5,
         stressed=None):
    metrics = {
        "annualized_return": annualized,
        "max_drawdown": drawdown,
        "sharpe": sharpe,
    }
    stressed = stressed or metrics
    return {
        "sleeve_a": name,
        "sleeve_b": "other",
        "weight_sleeve_a": weight,
        "calibration_0bp": metrics,
        "costs": {"10bp": {"calibration": stressed}},
    }


def test_target_gates_match_the_stated_strategy_objective():
    assert _passes_target({
        "annualized_return": 0.31,
        "max_drawdown": -0.11,
        "sharpe": 1.2,
    })
    assert not _passes_target({
        "annualized_return": 0.31,
        "max_drawdown": -0.11,
        "sharpe": 1.2,
    }, sharpe_floor=2.0)


def test_selection_uses_calibration_only_and_prefers_drawdown_buffer():
    safe = _row("safe", -0.05, 2.1, 0.40)
    high_return = _row("fast", -0.10, 3.0, 0.80)
    selected = select_calibration_candidate([high_return, safe])
    assert selected["sleeve_a"] == "safe"


def test_selection_requires_the_target_to_survive_ten_bp_stress():
    fragile = _row(
        "fragile", -0.04, 3.0, 0.60,
        stressed={"annualized_return": 0.28,
                  "max_drawdown": -0.07,
                  "sharpe": 2.0},
    )
    robust = _row("robust", -0.07, 2.0, 0.35)
    assert select_calibration_candidate([fragile, robust])["sleeve_a"] == "robust"


def test_selection_rejects_candidates_that_miss_calibration_gates():
    with pytest.raises(ValueError, match="10bp calibration target"):
        select_calibration_candidate([_row("bad", -0.13, 2.5, 0.50)])
