import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from reproducibility_audit import compare_reports


def test_equal_reports_pass(tmp_path):
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    payload = {"summary": {"days": 2, "final_value": 99.0, "total_return": -0.01,
                            "sharpe": 0.1, "max_drawdown": -0.2, "avg_turnover": 0.1,
                            "total_filled": 3, "total_rejected": 0}}
    left.write_text(json.dumps(payload), encoding="utf-8")
    right.write_text(json.dumps(payload), encoding="utf-8")
    assert compare_reports(left, right)["passed"] is True


def test_different_reports_fail(tmp_path):
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    left.write_text(json.dumps({"summary": {"days": 1}}), encoding="utf-8")
    right.write_text(json.dumps({"summary": {"days": 2}}), encoding="utf-8")
    assert compare_reports(left, right)["passed"] is False
