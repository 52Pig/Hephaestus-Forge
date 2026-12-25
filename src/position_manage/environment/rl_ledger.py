"""Auditable A-share cash, inventory, T+1 and NAV ledger."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import Dict, Iterable, Mapping, Optional, Set, Tuple


CENT = Decimal("0.01")


def money(value) -> Decimal:
    result = Decimal(str(value)).quantize(CENT, rounding=ROUND_HALF_UP)
    if not result.is_finite():
        raise ValueError("money value must be finite")
    return result


@dataclass
class Position:
    symbol: str
    quantity: int = 0
    sellable_quantity: int = 0
    cost_basis_cny: Decimal = Decimal("0.00")
    unsettled_by_date: Dict[str, int] = field(default_factory=dict)

    def validate(self) -> None:
        if self.quantity < 0 or self.sellable_quantity < 0 or self.sellable_quantity > self.quantity:
            raise ValueError("invalid long-only position quantities for %s" % self.symbol)
        if sum(self.unsettled_by_date.values()) > self.quantity - self.sellable_quantity:
            raise ValueError("unsettled shares exceed non-sellable shares for %s" % self.symbol)
        if any(int(q) < 0 for q in self.unsettled_by_date.values()):
            raise ValueError("unsettled quantities cannot be negative")


@dataclass(frozen=True)
class LedgerFill:
    fill_id: str
    order_id: str
    symbol: str
    side: str
    quantity: int
    price: float
    commission: float
    stamp_tax: float
    transfer_fee: float
    trade_date: str

    @property
    def total_fees(self) -> Decimal:
        return money(self.commission) + money(self.stamp_tax) + money(self.transfer_fee)


@dataclass(frozen=True)
class LedgerSnapshot:
    timestamp: str
    cash_cny: float
    available_cash_cny: float
    frozen_cash_cny: float
    other_assets_cny: float
    other_liabilities_cny: float
    positions: Mapping[str, Mapping[str, int]]
    nav_cny: float


@dataclass(frozen=True)
class FillFees:
    commission: float
    stamp_tax: float
    transfer_fee: float


class OrderFeeAccumulator:
    """Order-scoped minimum commission, including partial-fill increments."""

    def __init__(self, commission_rate: float = 0.00025, min_commission_cny: float = 5.0,
                 stamp_tax_rate: float = 0.0005, transfer_fee_rate: float = 0.00001):
        self.commission_rate = Decimal(str(commission_rate))
        self.min_commission = money(min_commission_cny)
        self.stamp_tax_rate = Decimal(str(stamp_tax_rate))
        self.transfer_fee_rate = Decimal(str(transfer_fee_rate))
        self._orders: Dict[str, Tuple[Decimal, Decimal]] = {}
        self._fills: Dict[str, Tuple[str, FillFees]] = {}
        self._fill_terms: Dict[str, Tuple[str, str, Decimal, int]] = {}

    def quote(self, order_id: str, fill_id: str, side: str, price: float, quantity: int) -> FillFees:
        if not order_id or not fill_id or quantity <= 0 or price <= 0:
            raise ValueError("order_id, fill_id, positive price and quantity are required")
        side = side.upper()
        if side not in ("BUY", "SELL"):
            raise ValueError("fee schedule only supports BUY and SELL")
        if fill_id in self._fills:
            old_order, fees = self._fills[fill_id]
            terms = (order_id, side, Decimal(str(price)), int(quantity))
            if old_order != order_id or self._fill_terms[fill_id] != terms:
                raise ValueError("fill_id was already recorded with different fill terms")
            return fees
        notional = money(Decimal(str(price)) * int(quantity))
        cumulative, assessed = self._orders.get(order_id, (Decimal("0.00"), Decimal("0.00")))
        new_assessed = max(money((cumulative + notional) * self.commission_rate), self.min_commission)
        commission = money(new_assessed - assessed)
        stamp = money(notional * self.stamp_tax_rate) if side == "SELL" else Decimal("0.00")
        transfer = money(notional * self.transfer_fee_rate)
        return FillFees(float(commission), float(stamp), float(transfer))

    def record(self, order_id: str, fill_id: str, side: str, price: float, quantity: int,
               fees: FillFees) -> None:
        side = side.upper()
        terms = (order_id, side, Decimal(str(price)), int(quantity))
        if fill_id in self._fills:
            if self._fills[fill_id] != (order_id, fees) or self._fill_terms[fill_id] != terms:
                raise ValueError("fill replay conflicts with previously recorded fees")
            return
        if not order_id or not fill_id or side not in ("BUY", "SELL") or quantity <= 0 or price <= 0:
            raise ValueError("invalid fill terms")
        expected = self.quote(order_id, fill_id, side, price, quantity)
        if fees != expected:
            raise ValueError("recorded fees differ from the order-scoped fee quote")
        notional = money(Decimal(str(price)) * int(quantity))
        cumulative, assessed = self._orders.get(order_id, (Decimal("0.00"), Decimal("0.00")))
        self._orders[order_id] = (cumulative + notional, assessed + money(fees.commission))
        self._fills[fill_id] = (order_id, fees)
        self._fill_terms[fill_id] = terms

    def snapshot(self) -> Dict[str, object]:
        return {
            "orders": {key: {"cumulative_filled_notional": float(v[0]),
                             "commission_assessed": float(v[1])}
                       for key, v in sorted(self._orders.items())},
            "fills": {key: {"order_id": v[0], "commission": v[1].commission,
                            "stamp_tax": v[1].stamp_tax, "transfer_fee": v[1].transfer_fee}
                      for key, v in sorted(self._fills.items())},
        }


class AccountLedger:
    """Single-account ledger with fill/event idempotence and explicit T+1.

    Position and valuation prices are unadjusted. Corporate action cash flows
    and share changes enter through versioned, uniquely identified events.
    """

    def __init__(self, initial_capital_cny: float = 100_000.0):
        initial = money(initial_capital_cny)
        if initial <= 0:
            raise ValueError("initial capital must be positive")
        self.cash = initial
        self.other_assets = Decimal("0.00")
        self.other_liabilities = Decimal("0.00")
        self.positions: Dict[str, Position] = {}
        self._fill_ids: Dict[str, LedgerFill] = {}
        self._event_ids: Set[str] = set()
        self._cash_reservations: Dict[str, Tuple[Decimal, int]] = {}
        self._share_reservations: Dict[str, Tuple[str, int]] = {}
        self._closed = False

    @property
    def frozen_cash(self) -> Decimal:
        return sum((value[0] for value in self._cash_reservations.values()), Decimal("0.00"))

    @property
    def available_cash(self) -> Decimal:
        return self.cash - self.frozen_cash

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("ledger episode is closed")

    def position(self, symbol: str) -> Position:
        return self.positions.setdefault(symbol, Position(symbol))

    def reserve_order(self, order_id: str, *, side: str, symbol: str, quantity: int,
                      cash_amount_cny: float = 0.0) -> None:
        self._ensure_open()
        if not order_id or quantity <= 0:
            raise ValueError("order_id and positive quantity are required")
        side = side.upper()
        if side == "BUY":
            amount = money(cash_amount_cny)
            if amount <= 0 or order_id in self._cash_reservations:
                raise ValueError("BUY needs a positive, unique cash reservation")
            if amount > self.available_cash:
                raise ValueError("cash reservation exceeds available cash")
            self._cash_reservations[order_id] = (amount, int(quantity))
        elif side == "SELL":
            if order_id in self._share_reservations:
                raise ValueError("duplicate sell reservation")
            already = sum(q for sym, q in self._share_reservations.values() if sym == symbol)
            available = self.position(symbol).sellable_quantity - already
            if quantity > available:
                raise ValueError("sell reservation exceeds T+1 sellable shares")
            self._share_reservations[order_id] = (symbol, int(quantity))
        else:
            raise ValueError("A-share ledger only supports BUY and SELL")

    def release_order(self, order_id: str) -> None:
        self._cash_reservations.pop(order_id, None)
        self._share_reservations.pop(order_id, None)

    def apply_fill(self, fill: LedgerFill) -> bool:
        """Book a fill once. Returns False for a replayed fill ID."""
        self._ensure_open()
        if not fill.fill_id:
            raise ValueError("fill_id is required for idempotent booking")
        if fill.fill_id in self._fill_ids:
            if self._fill_ids[fill.fill_id] != fill:
                raise ValueError("fill_id replay conflicts with previously booked fill")
            return False
        if not fill.order_id or not fill.symbol:
            raise ValueError("order_id and symbol are required")
        if fill.quantity <= 0 or fill.price <= 0:
            raise ValueError("fill quantity and raw execution price must be positive")
        if min(fill.commission, fill.stamp_tax, fill.transfer_fee) < 0:
            raise ValueError("fill fees cannot be negative")
        side = fill.side.upper()
        if side not in ("BUY", "SELL"):
            raise ValueError("A-share ledger only supports BUY and SELL")
        try:
            trade_day = date.fromisoformat(fill.trade_date).isoformat()
        except (TypeError, ValueError) as exc:
            raise ValueError("trade_date must be an ISO date") from exc
        if trade_day != fill.trade_date:
            raise ValueError("trade_date must use canonical YYYY-MM-DD format")
        qty = int(fill.quantity)
        gross = money(Decimal(str(fill.price)) * qty)
        fees = fill.total_fees
        pos = self.positions.get(fill.symbol, Position(fill.symbol))
        if side == "BUY":
            reservation = self._cash_reservations.get(fill.order_id)
            own_reserved = reservation[0] if reservation else Decimal("0.00")
            if gross + fees > self.available_cash + own_reserved:
                raise ValueError("BUY fill exceeds available and reserved cash")
            new_quantity = pos.quantity + qty
            new_unsettled = dict(pos.unsettled_by_date)
            new_unsettled[trade_day] = new_unsettled.get(trade_day, 0) + qty
            new_cost = pos.cost_basis_cny + gross + fees
            new_cash = self.cash - gross - fees
            if new_cash < 0:
                raise ValueError("BUY fill would make cash negative")
            # Commit only after every check has passed.
            pos.quantity, pos.unsettled_by_date, pos.cost_basis_cny = new_quantity, new_unsettled, new_cost
            self.positions[fill.symbol] = pos
            self.cash = new_cash
            if fill.order_id in self._cash_reservations:
                self._reduce_cash_reservation(fill.order_id, qty)
        elif side == "SELL":
            reserved = self._share_reservations.get(fill.order_id)
            already_reserved = sum(q for sym, q in self._share_reservations.values()
                                   if sym == fill.symbol) if reserved is None else 0
            if reserved is not None:
                if reserved[0] != fill.symbol or qty > reserved[1]:
                    raise ValueError("SELL fill does not match its share reservation")
                other_reserved = sum(q for oid, (sym, q) in self._share_reservations.items()
                                     if sym == fill.symbol and oid != fill.order_id)
                if pos.sellable_quantity - other_reserved < qty:
                    raise ValueError("SELL fill exceeds T+1 sellable shares")
            elif pos.sellable_quantity - already_reserved < qty:
                raise ValueError("SELL fill exceeds unreserved T+1 sellable shares")
            if qty > pos.quantity:
                raise ValueError("SELL fill exceeds owned shares; short selling is disabled")
            average_cost = pos.cost_basis_cny / pos.quantity if pos.quantity else Decimal("0.00")
            new_cash = self.cash + gross - fees
            new_quantity = pos.quantity - qty
            new_sellable = pos.sellable_quantity - qty
            new_cost = max(Decimal("0.00"), pos.cost_basis_cny - average_cost * qty)
            new_unsettled = dict(pos.unsettled_by_date)
            # Selling is allowed only from sellable inventory, so unsettled
            # lots remain untouched. Adjust sellable lots by FIFO at settlement.
            candidate = Position(fill.symbol, new_quantity, new_sellable, new_cost, new_unsettled)
            candidate.validate()
            if reserved is not None:
                self._reduce_share_reservation(fill.order_id, qty)
            pos.quantity, pos.sellable_quantity = new_quantity, new_sellable
            pos.cost_basis_cny, pos.unsettled_by_date = new_cost, new_unsettled
            self.positions[fill.symbol] = pos
            self.cash = new_cash
        pos.validate()
        self._fill_ids[fill.fill_id] = fill
        return True

    def _reduce_cash_reservation(self, order_id: str, filled_qty: int) -> None:
        # Release this fill's pro-rata reservation; unused cash becomes
        # available and the unfilled quantity retains its proportional share.
        remaining, remaining_qty = self._cash_reservations[order_id]
        if filled_qty >= remaining_qty:
            self._cash_reservations.pop(order_id, None)
            return
        released = (remaining * Decimal(filled_qty) / Decimal(remaining_qty)).quantize(CENT)
        self._cash_reservations[order_id] = (max(Decimal("0.00"), remaining - released),
                                             remaining_qty - filled_qty)

    def _reduce_share_reservation(self, order_id: str, filled_qty: int) -> None:
        symbol, reserved = self._share_reservations[order_id]
        left = reserved - filled_qty
        if left <= 0:
            self._share_reservations.pop(order_id, None)
        else:
            self._share_reservations[order_id] = (symbol, left)

    def settle(self, trade_date: str) -> None:
        """Shares bought before trade_date become sellable for this session."""
        self._ensure_open()
        current = date.fromisoformat(trade_date)
        for pos in self.positions.values():
            newly_settled = 0
            for acquired, qty in list(pos.unsettled_by_date.items()):
                if date.fromisoformat(acquired) < current:
                    newly_settled += qty
                    del pos.unsettled_by_date[acquired]
            pos.sellable_quantity += newly_settled
            pos.validate()

    def apply_account_event(self, event: Mapping[str, object]) -> bool:
        """Apply a schema-compatible corporate action or account event once."""
        self._ensure_open()
        event_id = str(event.get("event_id", ""))
        if not event_id:
            raise ValueError("account event requires event_id")
        if event_id in self._event_ids:
            return False
        symbol = event.get("symbol")
        cash_delta = money(event.get("cash_delta", 0))
        asset_delta = money(event.get("other_asset_delta", 0))
        liability_delta = money(event.get("other_liability_delta", 0))
        share_delta = int(event.get("share_delta", 0))
        sellable_delta = int(event.get("sellable_share_delta", 0))
        new_cash = self.cash + cash_delta
        new_assets = self.other_assets + asset_delta
        new_liabilities = self.other_liabilities + liability_delta
        if cash_delta < 0 and -cash_delta > self.available_cash:
            raise ValueError("account event would overdraw available cash")
        if (share_delta or sellable_delta) and not symbol:
            raise ValueError("share event requires a symbol")
        candidate_position = None
        if symbol:
            old = self.positions.get(str(symbol), Position(str(symbol)))
            pos = Position(old.symbol, old.quantity, old.sellable_quantity,
                           old.cost_basis_cny, dict(old.unsettled_by_date))
            if pos.quantity + share_delta < 0 or pos.sellable_quantity + sellable_delta < 0:
                raise ValueError("corporate action would create a negative holding")
            pos.quantity += share_delta
            pos.sellable_quantity += sellable_delta
            if event.get("event_type") in ("BONUS_SHARES", "STOCK_SPLIT"):
                raw_effective_date = event.get("trade_date", event.get("effective_at"))
                if not raw_effective_date:
                    raise ValueError("share issuance event requires trade_date or effective_at")
                effective_date = str(raw_effective_date)[:10]
                try:
                    if date.fromisoformat(effective_date).isoformat() != effective_date:
                        raise ValueError
                except ValueError as exc:
                    raise ValueError("share issuance event date must be ISO YYYY-MM-DD") from exc
                pos.unsettled_by_date[effective_date] = (
                    pos.unsettled_by_date.get(effective_date, 0)
                    + max(0, share_delta - sellable_delta)
                )
            pos.validate()
            candidate_position = pos
        if new_assets < 0 or new_liabilities < 0 or new_cash < 0:
            raise ValueError("account event creates negative assets/liabilities")
        # Commit after validating the complete event.
        self.cash, self.other_assets, self.other_liabilities = new_cash, new_assets, new_liabilities
        if candidate_position is not None:
            self.positions[str(symbol)] = candidate_position
        self._event_ids.add(event_id)
        return True

    def apply_corporate_action(self, event, *, accounting_phase: str = "POST_DECISION",
                               effective_at: Optional[str] = None) -> bool:
        """Apply a validated :class:`CorporateActionEvent` without field drift.

        Keeping this adapter next to the generic account-event path makes the
        source-traceable event type the normal replay entry point while
        retaining compatibility with persisted daily records.
        """
        from data.common.corporate_actions import CorporateActionEvent
        if not isinstance(event, CorporateActionEvent):
            raise TypeError("event must be a CorporateActionEvent")
        return self.apply_account_event(event.to_account_event(
            effective_at=effective_at, accounting_phase=accounting_phase))

    def nav(self, raw_close_by_symbol: Mapping[str, float]) -> Decimal:
        value = self.cash + self.other_assets - self.other_liabilities
        for symbol, pos in self.positions.items():
            if pos.quantity:
                if symbol not in raw_close_by_symbol:
                    raise ValueError("missing raw mark price for held security %s" % symbol)
                price = Decimal(str(raw_close_by_symbol[symbol]))
                if not price.is_finite() or price <= 0:
                    raise ValueError("raw mark price must be positive for %s" % symbol)
                value += money(price * pos.quantity)
        if value <= 0:
            raise ValueError("NAV must remain positive")
        return value.quantize(CENT, rounding=ROUND_HALF_UP)

    def reward(self, nav_before: float, raw_close_by_symbol: Mapping[str, float],
               *, extra_penalty: float = 0.0) -> Dict[str, float]:
        import math
        before = money(nav_before)
        after = self.nav(raw_close_by_symbol)
        if before <= 0:
            raise ValueError("nav_before must be positive")
        simple = float((after - before) / before)
        log_return = math.log(float(after / before))
        penalty = float(extra_penalty)
        return {"nav_after": float(after), "reward_nav_return": simple,
                "reward_log_return": log_return, "reward_cost_adjusted": log_return,
                "reward_penalty": penalty, "reward_total": log_return + penalty}

    def snapshot(self, timestamp: str, raw_close_by_symbol: Mapping[str, float]) -> LedgerSnapshot:
        nav = self.nav(raw_close_by_symbol)
        return LedgerSnapshot(
            timestamp=timestamp, cash_cny=float(self.cash), available_cash_cny=float(self.available_cash),
            frozen_cash_cny=float(self.frozen_cash), other_assets_cny=float(self.other_assets),
            other_liabilities_cny=float(self.other_liabilities),
            positions={s: {"quantity": p.quantity, "sellable_quantity": p.sellable_quantity,
                           "unsettled_quantity": p.quantity - p.sellable_quantity}
                       for s, p in sorted(self.positions.items()) if p.quantity},
            nav_cny=float(nav),
        )

    def close_episode(self) -> None:
        if self._cash_reservations or self._share_reservations:
            raise RuntimeError("cannot close episode while orders remain reserved")
        self._closed = True

