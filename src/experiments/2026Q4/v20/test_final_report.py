import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from final_report import assemble


def test_final_report_forces_go_live_false(tmp_path):
    normal = tmp_path / "normal.json"
    stress = tmp_path / "stress.json"
    folds = tmp_path / "folds.json"
    payload = {"summary": {"days": 1, "total_return": 0.1, "sharpe": 1.0,
                            "max_drawdown": -0.1}}
    for path in (normal, stress):
        path.write_text(json.dumps(payload), encoding="utf-8")
    folds.write_text(json.dumps({"folds": []}), encoding="utf-8")
    result = assemble(normal, stress, folds, tmp_path / "final.json")
    assert result["go_live"] is False
