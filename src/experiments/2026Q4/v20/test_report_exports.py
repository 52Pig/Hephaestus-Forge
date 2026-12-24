import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from report_exports import export_report


def test_report_exports_period_files(tmp_path):
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"summary": {}, "daily": [
        {"date": "20200101", "value": 1_000_000, "cash": 1_000_000,
         "positions_value": 0, "turnover": 0.0},
        {"date": "20200102", "value": 1_010_000, "cash": 1_000_000,
         "positions_value": 10_000, "turnover": 0.1},
    ]}), encoding="utf-8")
    result = export_report(report, tmp_path / "exports")
    assert result["yearly_periods"] == 1
    assert (tmp_path / "exports" / "monthly_returns.csv").exists()
    assert (tmp_path / "exports" / "equity_curve.png").exists()
    assert (tmp_path / "exports" / "period_returns.png").exists()
