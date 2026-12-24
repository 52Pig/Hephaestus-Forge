import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from data_readiness import inspect


def test_readiness_reports_missing_optional_inputs(tmp_path):
    path = tmp_path / "feeds"
    path.mkdir()
    row = {"date": "2021-01-04", "codes": [], "scores": [], "bars": {}}
    (path / "execution_2021.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    result = inspect(path, years=[2021])
    assert result["statuses"]["execution_audit"] is True
    assert result["statuses"]["industry_exposure"] is False
    assert result["ready_for_all_tasks"] is False
