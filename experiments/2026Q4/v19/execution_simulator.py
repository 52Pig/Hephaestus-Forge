"""Conservative daily A-share execution simulator for V19 backtests."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable


class RejectReason(str, Enum):
    FILLED = "filled"
    PARTIAL = "partial_filled"
    LIMIT_UP = "rejected_limit_up"
    LIMIT_DOWN = "rejected_limit_down"
    SUSPENDED = "rejected_suspended"
    T1 = "blocked_t1"
    CASH = "insufficient_cash"
    LIQUIDITY = "insufficient_opening_volume"
    LOT = "invalid_lot"
    PRICE = "invalid_price"


@dataclass(frozen=True)
class Bar:
    close: float
    open: float
    high: float
    low: float
    volume: int
    amount: float
    limit_up: float | None = None
    limit_down: float | None = None
    suspended: bool = False
    buy_queue_empty: bool = False
    sell_queue_empty: bool = False
    reference_price: float | None = None


@dataclass(frozen=True)
class Order:
    code: str
    side: str
    quantity: int
    price: float | None = None


@dataclass(frozen=True)
class Fill:
    code: str
    side: str
    requested: int
    filled: int
    price: float
    fee: float
    reason: RejectReason


class AShareExecutionSimulator:
    def __init__(self, cash: float, commission_rate: float = 0.0003,
                 stamp_tax_rate: float = 0.0005, transfer_rate: float = 0.00001,
                 participation: float = 0.1, lot_size: int = 100) -> None:
        self.cash = float(cash)
        self.commission_rate = commission_rate
        self.stamp_tax_rate = stamp_tax_rate
        self.transfer_rate = transfer_rate
        self.participation = participation
        self.lot_size = lot_size
        self.positions: Dict[str, int] = {}
        self.bought_today: Dict[str, int] = {}

    def execute(self, order: Order, bar: Bar) -> Fill:
        if order.quantity <= 0 or order.quantity % self.lot_size != 0:
            return Fill(order.code, order.side, order.quantity, 0, 0.0, 0.0, RejectReason.LOT)
        # An order is evaluated at the opening auction.  The close is an
        # end-of-day observation and must not be used to reject a T+1 open
        # order or to leak future information into selection.
        if bar.suspended or bar.open <= 0:
            return Fill(order.code, order.side, order.quantity, 0, 0.0, 0.0, RejectReason.SUSPENDED)
        price = float(order.price or bar.open or bar.close)
        if price <= 0:
            return Fill(order.code, order.side, order.quantity, 0, 0.0, 0.0, RejectReason.PRICE)
        if order.side == "buy" and bar.limit_up is not None and price >= bar.limit_up and bar.sell_queue_empty:
            return Fill(order.code, order.side, order.quantity, 0, price, 0.0, RejectReason.LIMIT_UP)
        if order.side == "sell":
            if self.bought_today.get(order.code, 0) >= order.quantity:
                return Fill(order.code, order.side, order.quantity, 0, price, 0.0, RejectReason.T1)
            if bar.limit_down is not None and price <= bar.limit_down and bar.buy_queue_empty:
                return Fill(order.code, order.side, order.quantity, 0, price, 0.0, RejectReason.LIMIT_DOWN)
        available = int(bar.volume * self.participation) // self.lot_size * self.lot_size
        if available <= 0:
            return Fill(order.code, order.side, order.quantity, 0, price, 0.0, RejectReason.LIQUIDITY)
        quantity = min(order.quantity, available)
        if order.side == "sell":
            quantity = min(quantity, self.positions.get(order.code, 0) - self.bought_today.get(order.code, 0))
        else:
            gross = quantity * price
            fee = gross * (self.commission_rate + self.transfer_rate)
            quantity = min(quantity, int(self.cash / (price * (1 + self.commission_rate + self.transfer_rate)) // self.lot_size) * self.lot_size)
        if quantity <= 0:
            return Fill(order.code, order.side, order.quantity, 0, price, 0.0, RejectReason.CASH)
        gross = quantity * price
        fee = gross * (self.commission_rate + self.transfer_rate)
        if order.side == "sell":
            fee += gross * self.stamp_tax_rate
            self.cash += gross - fee
            self.positions[order.code] = self.positions.get(order.code, 0) - quantity
        else:
            self.cash -= gross + fee
            self.positions[order.code] = self.positions.get(order.code, 0) + quantity
            self.bought_today[order.code] = self.bought_today.get(order.code, 0) + quantity
        reason = RejectReason.FILLED if quantity == order.quantity else RejectReason.PARTIAL
        return Fill(order.code, order.side, order.quantity, quantity, price, fee, reason)

    def next_trading_day(self) -> None:
        self.bought_today.clear()

    def execute_many(self, orders: Iterable[Order], bars: Dict[str, Bar]) -> list[Fill]:
        return [self.execute(order, bars[order.code]) for order in orders if order.code in bars]
