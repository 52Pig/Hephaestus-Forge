"""Strict raw/feature market-bar normalization for the RL pipeline.

Execution and account valuation must never consume adjusted bars.  This module
keeps the two representations explicit and refuses ambiguous volume units or
vendor composite adjustment factors.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from datetime import date, datetime
from typing import Any, Mapping, Optional


class MarketDataContractError(ValueError):
    """Raised when a bar cannot be assigned an unambiguous market-data meaning."""


@dataclass(frozen=True)
class RawMarketBar:
    symbol: str
    trade_date: str
    open: float
    high: float
    low: float
    close: float
    volume_shares: float
    amount_cny: float
    source: str
    volume_unit: str = "shares"
    data_validity: str = "valid"

    def __post_init__(self) -> None:
        if not self.symbol or not self.trade_date or not self.source:
            raise MarketDataContractError("symbol, trade_date and source are required")
        if self.volume_unit != "shares":
            raise MarketDataContractError("execution volume must be explicitly in shares")
        values = (self.open, self.high, self.low, self.close,
                  self.volume_shares, self.amount_cny)
        if any(not math.isfinite(float(value)) for value in values):
            raise MarketDataContractError("raw bar contains a non-finite value")
        if min(self.open, self.high, self.low, self.close) <= 0:
            raise MarketDataContractError("raw prices must be positive")
        if self.high < max(self.open, self.low, self.close) or self.low > min(self.open, self.high, self.close):
            raise MarketDataContractError("raw OHLC values are inconsistent")
        if self.volume_shares < 0 or self.amount_cny < 0:
            raise MarketDataContractError("raw volume and amount cannot be negative")
        if self.data_validity not in {"valid", "halt", "missing"}:
            raise MarketDataContractError("invalid data_validity")


def _number(row: Mapping[str, Any], name: str) -> float:
    try:
        return float(row[name])
    except (KeyError, TypeError, ValueError) as exc:
        raise MarketDataContractError(f"missing or invalid {name}") from exc


def normalize_raw_bar(row: Mapping[str, Any], *, symbol: str,
                     trade_date: str, source: str,
                     volume_unit: str = "shares",
                     data_validity: str = "valid") -> RawMarketBar:
    """Parse a raw, unadjusted bar.  ``adj_factor`` is intentionally ignored."""
    if volume_unit != "shares":
        raise MarketDataContractError(
            "volume unit is not audited; provide a share-unit conversion before execution")
    normalized_date = str(trade_date)
    try:
        if re.fullmatch(r"\d{8}", normalized_date):
            datetime.strptime(normalized_date, "%Y%m%d")
        else:
            date.fromisoformat(normalized_date)
    except ValueError as exc:
        raise MarketDataContractError("trade_date must be YYYY-MM-DD or YYYYMMDD") from exc
    return RawMarketBar(
        symbol=str(symbol).upper(), trade_date=normalized_date,
        open=_number(row, "open"), high=_number(row, "high"),
        low=_number(row, "low"), close=_number(row, "close"),
        volume_shares=_number(row, "volume"), amount_cny=_number(row, "amount"),
        source=str(source), volume_unit=volume_unit, data_validity=data_validity,
    )


def split_adjusted_volume(raw_volume_shares: float, *, split_price_multiplier: Optional[float]) -> float:
    """Return a feature-only split-adjusted share count.

    The multiplier must exclude cash dividends and other composite corporate
    actions.  No multiplier means the feature is unavailable, rather than raw
    volume being silently transformed.
    """
    if split_price_multiplier is None:
        raise MarketDataContractError("split-only factor is required for adjusted volume")
    factor = float(split_price_multiplier)
    if not math.isfinite(factor) or factor <= 0:
        raise MarketDataContractError("split-only factor must be positive and finite")
    value = float(raw_volume_shares) / factor
    if not math.isfinite(value) or value < 0:
        raise MarketDataContractError("adjusted volume is invalid")
    return value
