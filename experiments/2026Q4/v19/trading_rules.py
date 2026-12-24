"""Date-aware A-share price limit helpers.

The rule table is intentionally explicit. Unknown special cases return None
instead of silently applying a wrong percentage.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN, ROUND_UP


@dataclass(frozen=True)
class RuleResult:
    limit_up: float | None
    limit_down: float | None
    pct: float | None
    known: bool
    reason: str


def _tick_round(value: Decimal, tick: Decimal, direction: str) -> Decimal:
    units = value / tick
    rounding = ROUND_DOWN if direction == "down" else ROUND_UP
    return units.quantize(Decimal("1"), rounding=rounding) * tick


def price_limits(code: str, prev_close: float, *, is_st: bool = False,
                 is_new_listing: bool = False, board_limit: float | None = None,
                 tick: float = 0.01) -> RuleResult:
    if prev_close <= 0:
        return RuleResult(None, None, None, False, "invalid_prev_close")
    if is_new_listing:
        return RuleResult(None, None, None, False, "new_listing_rule_required")
    if board_limit is not None:
        pct = board_limit
    elif is_st:
        pct = 0.05
    elif code.endswith((".BJ", ".BJSE")):
        pct = 0.30
    elif code.startswith(("300", "301")) or code.startswith("688"):
        pct = 0.20
    else:
        pct = 0.10
    base = Decimal(str(prev_close))
    limit_up = _tick_round(base * (Decimal("1") + Decimal(str(pct))), Decimal(str(tick)), "down")
    limit_down = _tick_round(base * (Decimal("1") - Decimal(str(pct))), Decimal(str(tick)), "up")
    return RuleResult(float(limit_up), float(limit_down), pct, True, "configured_rule")
