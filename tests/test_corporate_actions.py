import hashlib
import json

import pytest

from data.common.corporate_actions import CorporateActionEvent, audit_suspect_csv, load_events
from data.common.trading_status import TradingStatus, load_status_snapshot
from src.position_manage.environment.rl_ledger import AccountLedger, LedgerFill


def _hash(text="source"):
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def test_event_requires_traceable_source_and_converts_to_daily_account_event():
    event = CorporateActionEvent(
        event_id="div-1", symbol="600000.SH", event_type="CASH_DIVIDEND",
        effective_date="2026-01-08", cash_delta=12.34, source="provider://events/1",
        source_hash=_hash(),
    )
    account_event = event.to_account_event()
    assert account_event["effective_at"] == "2026-01-08T15:00:00+08:00"
    assert account_event["source_ref"].startswith("provider://events/1#sha256:")


def test_event_rejects_inferred_or_incomplete_fields():
    with pytest.raises(ValueError, match="missing fields"):
        CorporateActionEvent.from_mapping({"event_id": "x", "symbol": "600000.SH"})
    with pytest.raises(ValueError, match="source_hash"):
        CorporateActionEvent("x", "600000.SH", "CASH_DIVIDEND", "2026-01-01",
                             source="manual", source_hash="unknown")


def test_detector_csv_is_never_promoted_to_ledger(tmp_path):
    path = tmp_path / "suspects.csv"
    path.write_text("symbol,date,return_pct\n600000,2026-01-01,-0.2\n", encoding="utf-8")
    report = audit_suspect_csv(path)
    assert report["usable_as_event_ledger"] is False
    assert "event_type" in report["missing_required_fields"]


def test_load_events_rejects_duplicate_ids(tmp_path):
    payload = [{"event_id": "x", "symbol": None, "event_type": "CASH_DIVIDEND",
                "effective_date": "2026-01-01", "cash_delta": 1,
                "share_delta": 0, "sellable_share_delta": 0, "source": "s",
                "source_hash": _hash()}] * 2
    path = tmp_path / "events.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_events(path)


def test_ledger_corporate_action_cash_bonus_rights_and_idempotence():
    ledger = AccountLedger(100_000)
    ledger.apply_fill(LedgerFill("b", "o", "600000.SH", "BUY", 100, 10, 5, 0, 0, "2026-01-01"))
    ledger.settle("2026-01-02")
    assert ledger.apply_account_event({"event_id": "div", "event_type": "CASH_DIVIDEND",
        "symbol": "600000.SH", "cash_delta": 30, "share_delta": 0,
        "sellable_share_delta": 0})
    assert ledger.cash == 99_025
    assert not ledger.apply_account_event({"event_id": "div", "event_type": "CASH_DIVIDEND",
        "symbol": "600000.SH", "cash_delta": 30, "share_delta": 0,
        "sellable_share_delta": 0})
    ledger.apply_account_event({"event_id": "bonus", "event_type": "BONUS_SHARES",
        "symbol": "600000.SH", "cash_delta": 0, "share_delta": 50,
        "sellable_share_delta": 0, "trade_date": "2026-01-02"})
    assert ledger.position("600000.SH").quantity == 150
    assert ledger.position("600000.SH").sellable_quantity == 100
    ledger.apply_account_event({"event_id": "rights", "event_type": "RIGHTS_SUBSCRIPTION",
        "symbol": "600000.SH", "cash_delta": -100, "share_delta": 10,
        "sellable_share_delta": 0})
    assert ledger.position("600000.SH").quantity == 160
    assert ledger.cash == 98_925


def test_ledger_accepts_only_validated_corporate_action_object():
    ledger = AccountLedger(100_000)
    event = CorporateActionEvent("cash", None, "CASH_DIVIDEND", "2026-01-02",
                                 cash_delta=2, source="provider://cash", source_hash=_hash())
    assert ledger.apply_corporate_action(event)
    assert ledger.cash == 100_002
    with pytest.raises(TypeError):
        ledger.apply_corporate_action({"event_id": "x"})


def test_trading_status_requires_explicit_point_in_time_fields(tmp_path):
    row = {"symbol": "600000.SH", "trade_date": "2026-01-01", "listed": True,
           "is_suspended": False, "is_delisted": False, "upper_limit_raw": 11.0,
           "lower_limit_raw": 9.0, "source": "status://2026-01-01", "source_hash": _hash()}
    path = tmp_path / "status.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert load_status_snapshot(path)[0] == TradingStatus.from_mapping(row)
    row.pop("is_suspended")
    with pytest.raises(ValueError, match="missing fields"):
        TradingStatus.from_mapping(row)


def test_trading_status_snapshot_rejects_empty_and_mixed_dates(tmp_path):
    path = tmp_path / "status.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_status_snapshot(path)

    base = {"symbol": "600000.SH", "trade_date": "2026-01-01", "listed": True,
            "is_suspended": False, "is_delisted": False, "upper_limit_raw": 11.0,
            "lower_limit_raw": 9.0, "source": "status://daily", "source_hash": _hash()}
    second = dict(base, symbol="000001.SZ", trade_date="2026-01-02")
    path.write_text(json.dumps(base) + "\n" + json.dumps(second) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="multiple trade dates"):
        load_status_snapshot(path)


@pytest.mark.parametrize("upper,lower", [
    (float("inf"), 9.0),
    (11.0, float("nan")),
    (8.0, 9.0),
    (True, 9.0),
])
def test_trading_status_rejects_invalid_price_limits(upper, lower):
    row = {"symbol": "600000.SH", "trade_date": "2026-01-01", "listed": True,
           "is_suspended": False, "is_delisted": False, "upper_limit_raw": upper,
           "lower_limit_raw": lower, "source": "status://daily", "source_hash": _hash()}
    with pytest.raises(ValueError):
        TradingStatus.from_mapping(row)


def test_trading_status_snapshot_can_require_requested_trade_date(tmp_path):
    row = {"symbol": "600000.SH", "trade_date": "2026-01-01", "listed": True,
           "is_suspended": False, "is_delisted": False, "upper_limit_raw": 11.0,
           "lower_limit_raw": 9.0, "source": "status://daily", "source_hash": _hash()}
    path = tmp_path / "status.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert len(load_status_snapshot(path, expected_trade_date="2026-01-01")) == 1
    with pytest.raises(ValueError, match="does not match"):
        load_status_snapshot(path, expected_trade_date="2026-01-02")
