"""Point-in-time trading-status source contract.

Suspension, listing/delisting and price-limit flags must come from an explicit
historical source.  This loader deliberately does not infer a halt from a
missing bar or a limit from a return, because those inferences are not safe
for training or replay.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

from data.common.corporate_actions import HASH_RE


@dataclass(frozen=True)
class TradingStatus:
    symbol: str
    trade_date: str
    listed: bool
    is_suspended: bool
    is_delisted: bool
    upper_limit_raw: float | None
    lower_limit_raw: float | None
    source: str
    source_hash: str

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not re.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", self.symbol):
            raise ValueError(f"invalid A-share symbol: {self.symbol}")
        if not isinstance(self.trade_date, str):
            raise ValueError("trade_date must be canonical YYYY-MM-DD")
        try:
            if date.fromisoformat(self.trade_date).isoformat() != self.trade_date:
                raise ValueError
        except ValueError as exc:
            raise ValueError("trade_date must be canonical YYYY-MM-DD") from exc
        for field in ("listed", "is_suspended", "is_delisted"):
            if not isinstance(getattr(self, field), bool):
                raise TypeError(f"{field} must be an explicit boolean")
        for field in ("upper_limit_raw", "lower_limit_raw"):
            value = getattr(self, field)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(float(value)) or value <= 0
            ):
                raise ValueError(f"{field} must be positive or null")
        if (self.upper_limit_raw is not None and self.lower_limit_raw is not None
                and self.lower_limit_raw > self.upper_limit_raw):
            raise ValueError("lower limit cannot exceed upper limit")
        if (not isinstance(self.source, str) or not self.source.strip()
                or not isinstance(self.source_hash, str) or not HASH_RE.fullmatch(self.source_hash)):
            raise ValueError("source and source_hash are required")
        if self.is_delisted and self.listed:
            raise ValueError("delisted security cannot be listed on the same status row")

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "TradingStatus":
        if not isinstance(row, Mapping):
            raise TypeError("trading status row must be an object")
        required = {"symbol", "trade_date", "listed", "is_suspended", "is_delisted",
                    "upper_limit_raw", "lower_limit_raw", "source", "source_hash"}
        missing = sorted(required - set(row))
        if missing:
            raise ValueError("trading status missing fields: " + ", ".join(missing))
        return cls(**{key: row[key] for key in required})


def load_status_snapshot(path: str | Path, *, expected_trade_date: str | None = None) -> list[TradingStatus]:
    """Load one non-empty, single-date status snapshot and reject duplicates."""
    source_path = Path(path)
    if expected_trade_date is not None:
        try:
            if date.fromisoformat(expected_trade_date).isoformat() != expected_trade_date:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise ValueError("expected_trade_date must be canonical YYYY-MM-DD") from exc
    rows = []
    for line_number, line in enumerate(source_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at line {line_number}") from exc
        rows.append(TradingStatus.from_mapping(row))
    if not rows:
        raise ValueError("trading status snapshot is empty")
    trade_dates = {row.trade_date for row in rows}
    if len(trade_dates) != 1:
        raise ValueError("trading status snapshot contains multiple trade dates")
    snapshot_date = next(iter(trade_dates))
    if expected_trade_date is not None and snapshot_date != expected_trade_date:
        raise ValueError("trading status snapshot date does not match expected_trade_date")
    symbols = [row.symbol for row in rows]
    if len(symbols) != len(set(symbols)):
        raise ValueError("duplicate symbol in trading status snapshot")
    return sorted(rows, key=lambda row: row.symbol)


__all__ = ["TradingStatus", "load_status_snapshot"]
