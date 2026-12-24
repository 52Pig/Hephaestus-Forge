import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from release_gate import evaluate


def test_gate_rejects_low_sharpe():
    result = evaluate({"total_return": 0.4, "sharpe": 0.7,
                       "max_drawdown": -0.1, "rejection_rate": 0.01})
    assert result["passed"] is False
    assert result["go_live"] is False
