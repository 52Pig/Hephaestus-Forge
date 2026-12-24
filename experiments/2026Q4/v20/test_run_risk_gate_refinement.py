import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from run_risk_gate_refinement import candidate_grid, target_checks


def test_candidate_grid_only_uses_stronger_bounded_risk_gates():
    candidates = candidate_grid()
    assert len(candidates) == 9
    assert all(candidate.exposure_mode == "daily_defensive" for candidate in candidates)
    assert {candidate.exposure_floor for candidate in candidates} == {0.01, 0.05, 0.10}
    assert {candidate.exposure_sensitivity for candidate in candidates} == {8.0, 12.0, 20.0}


def test_target_checks_require_all_three_strict_thresholds():
    passed = target_checks({"annualized_return": 0.301,
                            "max_drawdown": -0.119,
                            "sharpe": 1.001})
    assert all(passed.values())
    fail = target_checks({"annualized_return": 0.30,
                          "max_drawdown": -0.12,
                          "sharpe": 1.0})
    assert not any(fail.values())
