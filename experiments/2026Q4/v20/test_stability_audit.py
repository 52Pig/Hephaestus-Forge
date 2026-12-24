import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from stability_audit import audit


def test_detects_concentrated_year_and_exclusion_return(tmp_path):
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"summary": {"yearly_returns": {
        "2022": -0.1, "2023": 0.05, "2024": 0.5,
    }}}), encoding="utf-8")
    result = audit(report, "2024")
    assert result["concentrated"] is True
    assert result["positive_year_ratio"] == pytest.approx(2 / 3)
    assert result["return_excluding_year"] == pytest.approx(-0.055)
