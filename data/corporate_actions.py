"""Strict, source-traceable corporate-action events.

Price jumps and adjustment-factor rows are evidence for review, not ledger
events.  A ledger event must carry an effective date, signed account deltas,
and a verifiable source hash.  This module intentionally fails closed when a
field is missing instead of guessing a dividend or split from a price ratio.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import date, datetime, time, timedelta
from decimal import Decimal
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Optional, Sequence


SCHEMA_VERSION = "corporate_action_event/1.0.0"
EVENT_TYPES = frozenset({
    "CASH_DIVIDEND", "BONUS_SHARES", "STOCK_SPLIT", "RIGHTS_SUBSCRIPTION",
    "DELISTING_SETTLEMENT", "WITHHOLDING_TAX", "OTHER_CORPORATE_ACTION",
})
PHASES = frozenset({"PRE_DECISION", "POST_DECISION"})
HASH_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def _money(value: Any, field: str) -> float:
    try:
        result = Decimal(str(value))
    except Exception as exc:
        raise ValueError(f"{field} must be a finite decimal") from exc
    if not result.is_finite():
        raise ValueError(f"{field} must be a finite decimal")
    return float(result)


def _int_delta(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an integer") from exc
    if str(value).strip() not in (str(result), f"{result}.0"):
        raise ValueError(f"{field} must be an integer")
    return result


def normalize_symbol(value: Any, *, nullable: bool = False) -> Optional[str]:
    if value is None and nullable:
        return None
    symbol = str(value).strip().upper()
    if not re.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", symbol):
        raise ValueError(f"invalid A-share symbol: {value}")
    return symbol


@dataclass(frozen=True)
class CorporateActionEvent:
    event_id: str
    symbol: Optional[str]
    event_type: str
    effective_date: str
    cash_delta: float = 0.0
    share_delta: int = 0
    sellable_share_delta: int = 0
    source: str = ""
    source_hash: str = ""
    schema_version: str = SCHEMA_VERSION
    other_asset_delta: float = 0.0
    other_liability_delta: float = 0.0

    def __post_init__(self) -> None:
        if not self.event_id.strip():
            raise ValueError("event_id is required")
        if self.event_type not in EVENT_TYPES:
            raise ValueError(f"unsupported event_type: {self.event_type}")
        normalized = normalize_symbol(self.symbol, nullable=True)
        object.__setattr__(self, "symbol", normalized)
        try:
            canonical_date = date.fromisoformat(self.effective_date).isoformat()
        except (TypeError, ValueError) as exc:
            raise ValueError("effective_date must be YYYY-MM-DD") from exc
        if canonical_date != self.effective_date:
            raise ValueError("effective_date must use canonical YYYY-MM-DD")
        if self.symbol is None and (self.share_delta or self.sellable_share_delta):
            raise ValueError("share deltas require symbol")
        for field in ("cash_delta", "other_asset_delta", "other_liability_delta"):
            value = _money(getattr(self, field), field)
            object.__setattr__(self, field, value)
        for field in ("share_delta", "sellable_share_delta"):
            object.__setattr__(self, field, _int_delta(getattr(self, field), field))
        if not self.source.strip():
            raise ValueError("source is required")
        if not HASH_RE.fullmatch(self.source_hash):
            raise ValueError("source_hash must be sha256:<64 lowercase hex>")
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {self.schema_version}")

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "CorporateActionEvent":
        required = {"event_id", "symbol", "event_type", "effective_date",
                    "cash_delta", "share_delta", "sellable_share_delta", "source", "source_hash"}
        missing = sorted(required - set(row))
        if missing:
            raise ValueError("corporate action missing fields: " + ", ".join(missing))
        return cls(**{key: row[key] for key in required},
                   schema_version=row.get("schema_version", SCHEMA_VERSION),
                   other_asset_delta=row.get("other_asset_delta", 0.0),
                   other_liability_delta=row.get("other_liability_delta", 0.0))

    def to_account_event(self, *, effective_at: Optional[str] = None,
                         accounting_phase: str = "POST_DECISION") -> dict[str, Any]:
        if accounting_phase not in PHASES:
            raise ValueError("accounting_phase must be PRE_DECISION or POST_DECISION")
        if effective_at is None:
            effective_at = datetime.combine(date.fromisoformat(self.effective_date), time(15, 0),
                                            tzinfo=__import__("datetime").timezone(timedelta(hours=8))).isoformat()
        parsed = datetime.fromisoformat(effective_at.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError("effective_at must include a timezone")
        if parsed.date().isoformat() != self.effective_date:
            raise ValueError("effective_at date differs from effective_date")
        return {
            "event_id": self.event_id, "event_type": self.event_type,
            "accounting_phase": accounting_phase, "effective_at": parsed.isoformat(),
            "symbol": self.symbol, "cash_delta": self.cash_delta,
            "other_asset_delta": self.other_asset_delta,
            "other_liability_delta": self.other_liability_delta,
            "share_delta": self.share_delta,
            "sellable_share_delta": self.sellable_share_delta,
            "source_ref": f"{self.source}#{self.source_hash}",
        }


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def load_events(path: str | Path) -> list[CorporateActionEvent]:
    """Load JSON array or JSONL events; duplicate IDs and malformed rows fail."""
    source_path = Path(path)
    raw = source_path.read_text(encoding="utf-8")
    try:
        payload = json.loads(raw)
        rows = payload if isinstance(payload, list) else [payload]
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    events = [CorporateActionEvent.from_mapping(row) for row in rows]
    ids = [event.event_id for event in events]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate corporate action event_id")
    return events


def audit_suspect_csv(path: str | Path) -> dict[str, Any]:
    """Report why a detector CSV cannot serve as an event ledger."""
    source_path = Path(path)
    with source_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"event_id", "effective_date", "cash_delta", "share_delta",
                "sellable_share_delta", "event_type", "source", "source_hash"}
    fields = set(rows[0]) if rows else set()
    missing = sorted(required - fields)
    return {"path": str(source_path), "source_hash": file_sha256(source_path),
            "row_count": len(rows), "usable_as_event_ledger": False,
            "missing_required_fields": missing,
            "reason": "detector output is evidence for review; it has no signed, source-traceable ledger deltas"}


__all__ = ["CorporateActionEvent", "SCHEMA_VERSION", "EVENT_TYPES", "file_sha256",
           "load_events", "audit_suspect_csv"]
