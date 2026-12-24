import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from baseline_suite import build


def test_cash_baseline_is_zero_return(tmp_path):
    path = tmp_path / "result.json"
    path.write_text(json.dumps({"summary": {"days": 2, "total_return": -0.2,
                                             "sharpe": -1, "max_drawdown": -0.3}}), encoding="utf-8")
    result = build(path)
    assert result["cash_baseline"]["total_return"] == 0.0
    assert result["strategy_beats_cash"] is False
