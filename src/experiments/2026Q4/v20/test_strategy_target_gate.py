import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from strategy_target_gate import evaluate


def test_target_gate_requires_all_three_metrics_and_full_period():
    result = evaluate(
        {"final_value": 10_300_000, "annualized_return": 0.3229,
         "max_drawdown": -0.1131, "sharpe": 1.01},
        start_date="20180129", end_date="20260529",
    )
    assert result["passed"] is False
    assert result["checks"]["annualized_return"] is False
    assert result["checks"]["maximum_drawdown"] is False


def test_target_gate_requires_sharpe_above_one():
    summary = {"final_value": 10_400_000, "annualized_return": 0.33,
               "max_drawdown": -0.10, "sharpe": 1.0}
    result = evaluate(summary, start_date="20180129", end_date="20260529")
    assert result["passed"] is False
    assert result["checks"]["sharpe"] is False

    summary["sharpe"] = 1.01
    result = evaluate(summary, start_date="20180129", end_date="20260529")
    assert result["passed"] is True


def test_target_gate_rejects_incomplete_period_even_if_metrics_match():
    result = evaluate(
        {"final_value": 10_300_000, "annualized_return": 0.3229,
         "max_drawdown": -0.1131, "sharpe": 1.01},
        start_date="20210104", end_date="20251231",
    )
    assert result["passed"] is False
    assert result["checks"]["period_start"] is False
