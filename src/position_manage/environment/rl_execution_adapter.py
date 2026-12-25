"""Target-weight projection and raw-price A-share execution adapter."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, List, Tuple
import math

from .rl_ledger import AccountLedger, LedgerFill, OrderFeeAccumulator


@dataclass(frozen=True)
class Instrument:
    symbol: str
    raw_price: float
    adv20_cny: float
    industry: str
    halted: bool = False
    limit_up: bool = False
    limit_down: bool = False


@dataclass(frozen=True)
class ExecutionConfig:
    initial_capital_cny: float = 100_000.0
    max_single_weight: float = 0.08
    max_total_exposure: float = 0.80
    max_industry_weight: float = 0.20
    lot_size: int = 100
    cash_buffer: float = 0.02
    max_participation: float = 0.10


class RLExecutionAdapter:
    """Projects portfolio targets, applies T+1/market constraints, and books fills.

    All executable and NAV prices are raw, unadjusted prices. ADV is raw traded
    amount supplied by the point-in-time snapshot layer.
    """

    def __init__(self, ledger: AccountLedger | None = None,
                 config: ExecutionConfig | None = None):
        self.config = config or ExecutionConfig()
        self.ledger = ledger or AccountLedger(self.config.initial_capital_cny)
        self.fees = OrderFeeAccumulator()

    def project(self, raw: Mapping[str, float], instruments: Mapping[str, Instrument],
                nav: float, current_weights: Mapping[str, float] | None = None) -> Dict[str, float]:
        c = self.config
        current_weights = current_weights or {}
        out: Dict[str, float] = {}
        for symbol, value in raw.items():
            if symbol not in instruments or not math.isfinite(float(value)):
                continue
            weight = max(0.0, min(float(value), c.max_single_weight))
            if instruments[symbol].halted:
                weight = max(0.0, current_weights.get(symbol, 0.0))
            out[symbol] = weight
        industry_used: Dict[str, float] = {}
        for symbol in sorted(out):
            industry = instruments[symbol].industry
            room = max(0.0, c.max_industry_weight - industry_used.get(industry, 0.0))
            out[symbol] = min(out[symbol], room)
            industry_used[industry] = industry_used.get(industry, 0.0) + out[symbol]
        exposure_cap = min(c.max_total_exposure, 1.0 - c.cash_buffer)
        total = sum(out.values())
        if total > exposure_cap and total:
            factor = exposure_cap / total
            out = {s: w * factor for s, w in out.items()}
        return {s: round(w, 10) for s, w in out.items() if w > 0}

    def target_shares(self, weights: Mapping[str, float],
                      instruments: Mapping[str, Instrument], nav: float) -> Dict[str, int]:
        result = {}
        for symbol, weight in weights.items():
            ins = instruments[symbol]
            if ins.raw_price <= 0:
                raise ValueError("raw execution price must be positive")
            lot = self.config.lot_size
            result[symbol] = int(weight * nav / ins.raw_price // lot) * lot
        return result

    def _orders(self, target: Mapping[str, int], instruments: Mapping[str, Instrument],
                trade_date: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        orders, blocked = [], []
        held = {s: p.quantity for s, p in self.ledger.positions.items()}
        for symbol in sorted(set(target) | set(held)):
            delta = int(target.get(symbol, 0)) - held.get(symbol, 0)
            if not delta:
                continue
            side, qty = ("BUY", delta) if delta > 0 else ("SELL", -delta)
            ins = instruments.get(symbol)
            if ins is None:
                blocked.append({"symbol": symbol, "side": side, "qty": qty, "reason": "missing_instrument"})
                continue
            reason = "halted" if ins.halted else "limit_up" if side == "BUY" and ins.limit_up else "limit_down" if side == "SELL" and ins.limit_down else None
            if reason:
                blocked.append({"symbol": symbol, "side": side, "qty": qty, "reason": reason})
                continue
            if side == "SELL":
                sellable = self.ledger.position(symbol).sellable_quantity
                if sellable < qty:
                    blocked.append({"symbol": symbol, "side": side, "qty": qty - sellable,
                                    "reason": "t1_unavailable"})
                qty = min(qty, sellable)
            executable_before_liquidity = qty
            # Participation is based on raw traded amount, never adjusted
            # volume. This is the conservative ADV-only MVP execution cap.
            if ins.adv20_cny > 0:
                max_adv_qty = int((ins.adv20_cny * self.config.max_participation / ins.raw_price)
                                 // self.config.lot_size) * self.config.lot_size
                qty = min(qty, max_adv_qty)
            qty = qty // self.config.lot_size * self.config.lot_size
            liquidity_gap = executable_before_liquidity - qty
            if liquidity_gap > 0:
                blocked.append({"symbol": symbol, "side": side, "qty": liquidity_gap,
                                "reason": "participation_cap" if ins.adv20_cny > 0 else "adv_unavailable"})
            if qty <= 0:
                if side == "SELL" and liquidity_gap <= 0 and not any(
                        item["symbol"] == symbol and item["reason"] == "t1_unavailable" for item in blocked):
                    blocked.append({"symbol": symbol, "side": side, "qty": abs(delta), "reason": "below_lot_size"})
                elif side == "BUY":
                    blocked.append({"symbol": symbol, "side": side, "qty": abs(delta), "reason": "below_lot_size"})
                continue
            orders.append({"order_id": f"{trade_date}-{symbol}-{side}", "symbol": symbol,
                           "side": side, "qty": qty, "requested_qty": qty, "price_type": "MARKET",
                           "limit_price": None, "status": "SUBMITTED"})
        return orders, blocked

    def execute(self, decision_id: str, trade_date: str,
                target_weights: Mapping[str, float], instruments: Mapping[str, Instrument],
                mark_prices: Mapping[str, float], nav_before: float) -> Dict[str, Any]:
        projected = self.project(target_weights, instruments, nav_before)
        targets = self.target_shares(projected, instruments, nav_before)
        orders, blocked = self._orders(targets, instruments, trade_date)
        fills, unfilled = [], []
        for order in orders:
            symbol, oid, qty, side = order["symbol"], order["order_id"], order["qty"], order["side"]
            ins = instruments[symbol]
            if side == "BUY":
                reserve = ins.raw_price * qty * 1.02
                try:
                    self.ledger.reserve_order(oid, side=side, symbol=symbol,
                                              quantity=qty, cash_amount_cny=reserve)
                except ValueError as exc:
                    unfilled.append({"order_id": oid, "symbol": symbol, "side": side,
                                     "remaining_qty": qty, "target_gap_qty": qty, "reason": str(exc)})
                    continue
            else:
                self.ledger.reserve_order(oid, side=side, symbol=symbol, quantity=qty)
            fill_id = oid + "-fill-1"
            fee = self.fees.quote(oid, fill_id, side, ins.raw_price, qty)
            item = LedgerFill(fill_id, oid, symbol, side, qty, ins.raw_price,
                              fee.commission, fee.stamp_tax, fee.transfer_fee, trade_date)
            try:
                self.ledger.apply_fill(item)
                self.fees.record(oid, fill_id, side, ins.raw_price, qty, fee)
                fills.append({"order_id": oid, "symbol": symbol, "side": side, "qty": qty,
                              "price": ins.raw_price, "commission": fee.commission,
                              "stamp_tax": fee.stamp_tax, "transfer_fee": fee.transfer_fee,
                              "fee": float(item.total_fees)})
            except ValueError as exc:
                unfilled.append({"order_id": oid, "symbol": symbol, "side": side,
                                 "remaining_qty": qty, "target_gap_qty": qty, "reason": str(exc)})
            finally:
                self.ledger.release_order(oid)
        nav_after = float(self.ledger.nav(mark_prices))
        return {"decision_id": decision_id, "trade_date": trade_date,
                "low_action_pre_projection": dict(target_weights),
                "low_action_post_projection": projected, "target_positions": targets,
                "orders": orders, "fills": fills, "unfilled": unfilled,
                "t1_blocked": [item for item in blocked if item["reason"] == "t1_unavailable"],
                "limit_blocked": [item for item in blocked if item["reason"] in {"halted", "limit_up", "limit_down"}],
                "liquidity_blocked": [item for item in blocked if item["reason"] in {"participation_cap", "adv_unavailable", "below_lot_size"}],
                "nav_before": nav_before,
                "nav_after": nav_after, "reward_nav_return": (nav_after-nav_before)/nav_before,
                "reward_log_return": math.log(nav_after/nav_before)}
