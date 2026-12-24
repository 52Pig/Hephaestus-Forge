"""Point-in-time market snapshots for hierarchical RL.

Execution and valuation fields are always raw/unadjusted.  Adjusted values may
be carried separately for features, but are never accepted as executable bars.
The module deliberately rejects incomplete point-in-time metadata rather than
silently substituting today's universe or industry labels.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
import hashlib
import json
import math
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple


def _aware_datetime(value: Any, field: str) -> datetime:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, str):
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        raise TypeError("%s must be an ISO datetime" % field)
    if result.tzinfo is None or result.utcoffset() != timedelta(hours=8):
        raise ValueError("%s must include Asia/Shanghai (+08:00) timezone" % field)
    return result


def _finite_number(value: Any, field: str, *, minimum: Optional[float] = None) -> float:
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise ValueError("%s must be finite and >= %s" % (field, minimum))
    return result


@dataclass(frozen=True)
class SecuritySnapshot:
    symbol: str
    industry: str
    listed: bool
    is_st: bool
    is_suspended: bool
    is_delisted: bool
    trade_date: str
    raw_open: float
    raw_high: float
    raw_low: float
    raw_close: float
    raw_volume_shares: float
    raw_amount_cny: float
    previous_raw_close: Optional[float]
    upper_limit_raw: Optional[float]
    lower_limit_raw: Optional[float]
    lot_size: int
    adv20_raw_amount_cny: Optional[float]
    feature_adjustment_factor: Optional[float]
    features: Tuple[float, ...]
    source_updated_at: str

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any], trade_date: date) -> "SecuritySnapshot":
        required = {
            "symbol", "industry", "listed", "is_st", "is_suspended", "is_delisted",
            "raw_open", "raw_high", "raw_low", "raw_close", "raw_volume_shares",
            "raw_amount_cny", "lot_size", "features", "source_updated_at",
        }
        missing = sorted(required - set(row))
        if missing:
            raise ValueError("PIT row missing required fields: %s" % ", ".join(missing))
        symbol = str(row["symbol"])
        if len(symbol) != 9 or symbol[6:] not in (".SH", ".SZ", ".BJ") or not symbol[:6].isdigit():
            raise ValueError("invalid A-share symbol: %s" % symbol)
        if not isinstance(row["listed"], bool) or not isinstance(row["is_st"], bool):
            raise TypeError("listed and is_st must be explicit booleans")
        if not isinstance(row["is_suspended"], bool) or not isinstance(row["is_delisted"], bool):
            raise TypeError("is_suspended and is_delisted must be explicit booleans")
        industry = str(row["industry"]).strip()
        if not industry:
            raise ValueError("PIT industry is required for %s" % symbol)
        updated = _aware_datetime(row["source_updated_at"], "source_updated_at")
        cutoff = datetime.combine(trade_date, datetime.max.time()).replace(tzinfo=updated.tzinfo)
        if updated > cutoff:
            raise ValueError("PIT source update is after the requested trade date for %s" % symbol)
        def optional_price(key: str) -> Optional[float]:
            value = row.get(key)
            return None if value is None else _finite_number(value, key, minimum=0.0)
        prices = {key: _finite_number(row[key], key, minimum=0.0)
                  for key in ("raw_open", "raw_high", "raw_low", "raw_close")}
        if not row["is_suspended"] and min(prices.values()) <= 0:
            raise ValueError("tradable raw OHLC values must be positive for %s" % symbol)
        if prices["raw_high"] < max(prices["raw_open"], prices["raw_close"], prices["raw_low"]):
            raise ValueError("raw_high is inconsistent for %s" % symbol)
        if prices["raw_low"] > min(prices["raw_open"], prices["raw_close"], prices["raw_high"]):
            raise ValueError("raw_low is inconsistent for %s" % symbol)
        raw_features = row["features"]
        if isinstance(raw_features, (str, bytes)):
            raise TypeError("features must be a numeric sequence")
        try:
            features = tuple(_finite_number(v, "features[%d]" % i)
                             for i, v in enumerate(raw_features))
        except TypeError as exc:
            raise TypeError("features must be a numeric sequence") from exc
        raw_lot_size = row["lot_size"]
        if isinstance(raw_lot_size, bool):
            raise TypeError("lot_size must be an integer")
        try:
            lot_size = int(raw_lot_size)
        except (TypeError, ValueError) as exc:
            raise ValueError("lot_size must be an integer") from exc
        if float(raw_lot_size) != lot_size:
            raise ValueError("lot_size must be an integer")
        if lot_size <= 0:
            raise ValueError("lot_size must be positive")
        factor = row.get("feature_adjustment_factor")
        if factor is not None:
            factor = _finite_number(factor, "feature_adjustment_factor", minimum=0.0)
            if factor == 0:
                raise ValueError("feature adjustment factor must be positive")
        return cls(
            symbol=symbol, industry=industry, listed=row["listed"], is_st=row["is_st"],
            is_suspended=row["is_suspended"], is_delisted=row["is_delisted"],
            trade_date=trade_date.isoformat(), **prices,
            raw_volume_shares=_finite_number(row["raw_volume_shares"], "raw_volume_shares", minimum=0.0),
            raw_amount_cny=_finite_number(row["raw_amount_cny"], "raw_amount_cny", minimum=0.0),
            previous_raw_close=optional_price("previous_raw_close"),
            upper_limit_raw=optional_price("upper_limit_raw"), lower_limit_raw=optional_price("lower_limit_raw"),
            lot_size=lot_size,
            adv20_raw_amount_cny=(None if row.get("adv20_raw_amount_cny") is None else
                                  _finite_number(row["adv20_raw_amount_cny"], "adv20_raw_amount_cny", minimum=0.0)),
            feature_adjustment_factor=factor, features=features,
            source_updated_at=updated.isoformat(),
        )


@dataclass(frozen=True)
class MarketSnapshot:
    trade_date: str
    decision_time: str
    feature_cutoff_time: str
    source_version: str
    calendar_version: str
    universe_snapshot_id: str
    rows: Tuple[SecuritySnapshot, ...]

    def __post_init__(self) -> None:
        trade_day = date.fromisoformat(self.trade_date)
        decision = _aware_datetime(self.decision_time, "decision_time")
        cutoff = _aware_datetime(self.feature_cutoff_time, "feature_cutoff_time")
        if cutoff > decision:
            raise ValueError("feature cutoff is later than decision time")
        if decision.date() > trade_day:
            raise ValueError("decision timestamp is after trade_date")
        for row in self.rows:
            source_update = _aware_datetime(row.source_updated_at, "source_updated_at")
            if source_update > cutoff:
                raise ValueError("PIT source update is after feature cutoff for %s" % row.symbol)
        symbols = [r.symbol for r in self.rows]
        if len(symbols) != len(set(symbols)):
            raise ValueError("snapshot contains duplicate symbols")
        if any(r.trade_date != self.trade_date for r in self.rows):
            raise ValueError("security row trade_date differs from snapshot")
        if not self.source_version or not self.calendar_version or not self.universe_snapshot_id:
            raise ValueError("snapshot source, calendar, and universe versions are required")

    @classmethod
    def build(cls, *, trade_date: date, decision_time: Any, feature_cutoff_time: Any,
              source_version: str, calendar_version: str, universe_snapshot_id: str,
              rows: Iterable[Mapping[str, Any]]) -> "MarketSnapshot":
        normalized = tuple(sorted((SecuritySnapshot.from_mapping(r, trade_date) for r in rows),
                                  key=lambda r: r.symbol))
        return cls(trade_date.isoformat(), _aware_datetime(decision_time, "decision_time").isoformat(),
                   _aware_datetime(feature_cutoff_time, "feature_cutoff_time").isoformat(),
                   source_version, calendar_version, universe_snapshot_id, normalized)

    @property
    def snapshot_hash(self) -> str:
        payload = json.dumps(self.to_dict(include_hash=False), sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False)
        return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self, *, include_hash: bool = True) -> Dict[str, Any]:
        result = {
            "trade_date": self.trade_date, "decision_time": self.decision_time,
            "feature_cutoff_time": self.feature_cutoff_time, "source_version": self.source_version,
            "calendar_version": self.calendar_version, "universe_snapshot_id": self.universe_snapshot_id,
            "price_basis": "raw_execution_adjusted_features",
            "rows": [asdict(row) for row in self.rows],
        }
        if include_hash:
            result["snapshot_hash"] = self.snapshot_hash
        return result

    def save(self, path: str) -> None:
        from pathlib import Path
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True,
                                        indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(destination)

    @classmethod
    def load(cls, path: str, *, verify_hash: bool = True) -> "MarketSnapshot":
        """Load a persisted snapshot and verify its content hash by default."""
        from pathlib import Path
        destination = Path(path)
        try:
            payload = json.loads(destination.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("market snapshot is unreadable JSON") from exc
        if not isinstance(payload, Mapping):
            raise ValueError("market snapshot must be an object")
        required = {"trade_date", "decision_time", "feature_cutoff_time", "source_version",
                    "calendar_version", "universe_snapshot_id", "rows"}
        missing = sorted(required - set(payload))
        if missing:
            raise ValueError("market snapshot missing fields: %s" % ", ".join(missing))
        if payload.get("price_basis") != "raw_execution_adjusted_features":
            raise ValueError("market snapshot price_basis is unsupported")
        try:
            trade_day = date.fromisoformat(str(payload["trade_date"]))
        except ValueError as exc:
            raise ValueError("market snapshot trade_date is invalid") from exc
        rows = payload["rows"]
        if not isinstance(rows, list):
            raise ValueError("market snapshot rows must be a list")
        snapshot = cls.build(
            trade_date=trade_day,
            decision_time=payload["decision_time"],
            feature_cutoff_time=payload["feature_cutoff_time"],
            source_version=str(payload["source_version"]),
            calendar_version=str(payload["calendar_version"]),
            universe_snapshot_id=str(payload["universe_snapshot_id"]),
            rows=rows,
        )
        stored_hash = payload.get("snapshot_hash")
        if verify_hash and stored_hash != snapshot.snapshot_hash:
            raise ValueError("market snapshot hash mismatch")
        return snapshot


def select_liquidity_candidates(snapshot: MarketSnapshot, *, max_candidates: int = 50,
                                existing_holdings: Iterable[str] = ()) -> Tuple[str, ...]:
    """Select a deterministic PIT liquidity slate and retain every existing holding."""
    if max_candidates <= 0:
        raise ValueError("max_candidates must be positive")
    holdings = set(existing_holdings)
    by_symbol = {r.symbol: r for r in snapshot.rows}
    missing = sorted(holdings - set(by_symbol))
    if missing:
        raise ValueError("held securities are missing from the complete PIT snapshot: %s" % missing)
    eligible = []
    for row in snapshot.rows:
        if row.listed and not row.is_delisted and not row.is_st and not row.is_suspended:
            if row.adv20_raw_amount_cny is None:
                raise ValueError("ADV20 raw amount is missing for eligible PIT row %s" % row.symbol)
            eligible.append(row)
    eligible.sort(key=lambda row: (-row.adv20_raw_amount_cny, row.symbol))
    chosen = [row.symbol for row in eligible[:max_candidates]]
    return tuple(chosen + sorted(holdings - set(chosen)))

