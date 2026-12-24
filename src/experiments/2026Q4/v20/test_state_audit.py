import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from state_audit import audit_report


def test_state_audit_checks_asset_identity(tmp_path):
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"daily": [{"date": "20200101", "cash": 50,
                                             "value": 100, "positions_value": 50,
                                             "positions": {"A": 100}}]}), encoding="utf-8")
    assert audit_report(path)["passed"] is True


def test_state_audit_rejects_negative_cash(tmp_path):
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"daily": [{"date": "20200101", "cash": -1,
                                             "value": 0, "positions_value": 1,
                                             "positions": {}}]}), encoding="utf-8")
    assert audit_report(path)["passed"] is False


def test_state_audit_rejects_stale_position_marks(tmp_path):
    path = tmp_path / "stale.json"
    rows = [
        {"date": "20200101", "cash": 0, "value": 100, "positions_value": 100,
         "positions": {"A": 100}, "last_trade_dates": {"A": "20200101"}},
        {"date": "20200102", "cash": 0, "value": 100, "positions_value": 100,
         "positions": {"A": 100}, "last_trade_dates": {"A": "20200101"}},
        {"date": "20200103", "cash": 0, "value": 100, "positions_value": 100,
         "positions": {"A": 100}, "last_trade_dates": {"A": "20200101"}},
    ]
    path.write_text(json.dumps({"daily": rows}), encoding="utf-8")
    result = audit_report(path, max_stale_trading_days=1)
    assert result["passed"] is False
    assert result["stale_mark_observations"] == 1
    assert result["max_mark_age_trading_days"] == 2


def test_state_audit_accepts_stale_value_only_after_explicit_haircut(tmp_path):
    path = tmp_path / "haircut.json"
    rows = [
        {"date": "20200101", "cash": 0, "value": 100, "positions_value": 100,
         "positions": {"A": 100}, "last_trade_dates": {"A": "20200101"}},
        {"date": "20200102", "cash": 0, "value": 100, "positions_value": 100,
         "positions": {"A": 100}, "last_trade_dates": {"A": "20200101"}},
        {"date": "20200103", "cash": 0, "value": 0, "positions_value": 0,
         "positions": {"A": 100}, "last_trade_dates": {"A": "20200101"},
         "stale_haircut_codes": ["A"]},
    ]
    path.write_text(json.dumps({"summary": {"stale_mark_haircut_days": 2},
                                "daily": rows}), encoding="utf-8")
    result = audit_report(path, max_stale_trading_days=1)
    assert result["passed"] is True
    assert result["stale_mark_observations"] == 0
