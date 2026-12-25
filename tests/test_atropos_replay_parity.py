"""Cross-engine replay audit. Set ATROPOS_ROOT to the Atropos checkout."""
from __future__ import annotations

import os
import json
import sys
from datetime import date
from pathlib import Path

import pytest


ATROPOS_ROOT = os.environ.get("ATROPOS_ROOT")
if not ATROPOS_ROOT:
    pytest.skip("set ATROPOS_ROOT to run the Forge/Atropos parity audit", allow_module_level=True)
sys.path.insert(0, str(Path(ATROPOS_ROOT).resolve().parent))

from atropos.data.schema import Bar
from atropos.execution.broker import SimulatedBroker
from atropos.execution.cost import AShareCostModel
from atropos.execution.fill import Fill, FillModel
from atropos.execution.order import Order, OrderSide
from atropos.portfolio.state import PortfolioTracker

from src.position_manage.environment.rl_ledger import AccountLedger, LedgerFill, OrderFeeAccumulator
from scripts.compare_rl_replays import compare_replays, load_jsonl


SYMBOL = "600000.SH"
DAY1, DAY2 = date(2026, 1, 5), date(2026, 1, 6)


class _FixtureFillModel(FillModel):
    def __init__(self, costs):
        self.costs = costs

    def simulate_fill(self, order, bar_data, prev_close=None):
        bar = bar_data.get(order.symbol)
        if bar is None:
            return None
        quantity = min(100, order.remaining_quantity)
        price = {DAY1: 10.0, DAY2: 10.2 if order.side == OrderSide.BUY else 10.3}[bar.date]
        cost = self.costs.calculate(order.side, price, quantity)
        return Fill(
            order_id=order.order_id, symbol=order.symbol, side=order.side,
            quantity=quantity, price=price, commission=cost.commission,
            stamp_tax=cost.stamp_tax, transfer_fee=cost.transfer_fee,
            timestamp=bar.date, remaining_quantity=order.remaining_quantity - quantity,
            client_order_id=order.client_order_id,
        )


def _bar(day, price):
    return Bar(SYMBOL, day, price, price, price, price, 100_000, 1_000_000)


def _forge_fill(ledger, fees, order_id, fill_id, side, qty, price, day):
    side_name = "BUY" if side == OrderSide.BUY else "SELL"
    charge = fees.quote(order_id, fill_id, side_name, price, qty)
    ledger.apply_fill(LedgerFill(fill_id, order_id, SYMBOL, side_name, qty, price,
                                 charge.commission, charge.stamp_tax,
                                 charge.transfer_fee, day.isoformat()))
    fees.record(order_id, fill_id, side_name, price, qty, charge)
    return charge


def _normalized_fill(order_id, side, qty, price, charge, day):
    get = charge.get if isinstance(charge, dict) else lambda key: getattr(charge, key)
    total = get("commission") + get("stamp_tax") + get("transfer_fee")
    return {"order_id": order_id, "symbol": SYMBOL, "side": side, "qty": qty,
            "price": price, "reference_price": price,
            "commission": get("commission"), "stamp_tax": get("stamp_tax"),
            "transfer_fee": get("transfer_fee"), "fee": total,
            "slippage_cost": 0.0, "fill_time": f"{day.isoformat()}T09:30:00"}


def _normalized_row(day, decision_id, cash_before, cash_after, nav_before, nav_after,
                    qty, sellable, orders, fills, blocked=None):
    return {"trade_date": day.isoformat(), "decision_id": decision_id,
            "actual_cash_before": cash_before, "actual_cash_after": cash_after,
            "nav_before": nav_before, "nav_after": nav_after,
            "actual_positions_after": {SYMBOL: {"quantity": qty,
                                                 "sellable_quantity": sellable}} if qty else {},
            "orders": orders, "fills": fills, "t1_blocked": blocked or []}


def test_fixed_fixture_matches_atropos_broker_and_forge_ledger(tmp_path):
    costs = AShareCostModel(stamp_tax_rate=0.0005, commission_rate=0.00025,
                            min_commission=5.0, transfer_fee_rate=0.00001)
    portfolio = PortfolioTracker(100_000)
    broker = SimulatedBroker(fill_model=_FixtureFillModel(costs), cost_model=costs,
                             lot_size=100, t1_settlement=True,
                             max_participation_rate=1, max_pending_sessions=3)
    broker.set_portfolio(portfolio)
    buy = Order("buy-1", SYMBOL, OrderSide.BUY, 200, timestamp=DAY1)
    assert broker.receive_order(buy) is None
    first_fills = broker.process_pending_orders(DAY1, {SYMBOL: _bar(DAY1, 10.0)})
    assert [f.quantity for f in first_fills] == [100]
    for fill in first_fills:
        assert portfolio.apply_fill(fill)
    blocked = Order("same-day-sell", SYMBOL, OrderSide.SELL, 100, timestamp=DAY1)
    assert "sellable shares" in broker.receive_order(blocked)
    atropos_day1_cash = portfolio.cash
    day1_nav_atropos = portfolio.cash + 100 * 10.0
    broker.settle(DAY1)
    atropos_day2_cash_before = portfolio.cash

    sell = Order("sell-1", SYMBOL, OrderSide.SELL, 100, timestamp=DAY2)
    assert broker.receive_order(sell) is None
    second_fills = broker.process_pending_orders(
        DAY2, {SYMBOL: _bar(DAY2, 10.2)})
    assert [(f.order_id, f.quantity, f.price) for f in second_fills] == [
        ("buy-1", 100, 10.2), ("sell-1", 100, 10.3)]
    for fill in second_fills:
        assert portfolio.apply_fill(fill)
    day2_nav_atropos = portfolio.cash + 100 * 10.2

    ledger, fees = AccountLedger(100_000), OrderFeeAccumulator()
    forge_buy_day1 = _forge_fill(ledger, fees, "buy-1", "buy-1:day1", OrderSide.BUY, 100, 10.0, DAY1)
    day1_nav_forge = float(ledger.nav({SYMBOL: 10.0}))
    with pytest.raises(ValueError, match=r"T\+1"):
        ledger.reserve_order("same-day-sell", side="SELL", symbol=SYMBOL, quantity=100)
    ledger.settle(DAY2.isoformat())
    forge_buy_day2 = _forge_fill(ledger, fees, "buy-1", "buy-1:day2", OrderSide.BUY, 100, 10.2, DAY2)
    ledger.reserve_order("sell-1", side="SELL", symbol=SYMBOL, quantity=100)
    forge_sell_day2 = _forge_fill(ledger, fees, "sell-1", "sell-1:day2", OrderSide.SELL, 100, 10.3, DAY2)
    ledger.release_order("sell-1")
    day2_nav_forge = float(ledger.nav({SYMBOL: 10.2}))

    assert abs(float(portfolio.cash) - float(ledger.cash)) <= 0.01
    assert abs(day1_nav_atropos - day1_nav_forge) <= 0.01
    assert abs(day2_nav_atropos - day2_nav_forge) <= 0.01
    assert portfolio.get_position(SYMBOL).quantity == ledger.position(SYMBOL).quantity == 100
    assert portfolio.get_position(SYMBOL).settled_quantity == ledger.position(SYMBOL).sellable_quantity == 0
    forge_day1_cash = 100_000.0 - 1_000.0 - forge_buy_day1.commission - forge_buy_day1.transfer_fee

    atropos_rows = [
        _normalized_row(DAY1, "d1", 100_000.0, atropos_day1_cash,
                       100_000.0, day1_nav_atropos, 100, 0,
                       [{"order_id": "buy-1", "symbol": SYMBOL, "side": "BUY",
                         "qty": 200, "status": "PARTIALLY_FILLED"}],
                       [_normalized_fill("buy-1", "BUY", 100, 10.0,
                                         {"commission": first_fills[0].commission,
                                          "stamp_tax": first_fills[0].stamp_tax,
                                          "transfer_fee": first_fills[0].transfer_fee}, DAY1)],
                       [{"symbol": SYMBOL, "side": "SELL", "qty": 100,
                         "reason": "t1_unavailable"}]),
        _normalized_row(DAY2, "d2", atropos_day2_cash_before,
                       portfolio.cash, day1_nav_atropos, day2_nav_atropos,
                       portfolio.get_position(SYMBOL).quantity,
                       portfolio.get_position(SYMBOL).settled_quantity,
                       [{"order_id": "buy-1", "symbol": SYMBOL, "side": "BUY",
                         "qty": 200, "status": "FILLED"},
                        {"order_id": "sell-1", "symbol": SYMBOL, "side": "SELL",
                         "qty": 100, "status": "FILLED"}],
                       [_normalized_fill("buy-1", "BUY", 100, 10.2,
                                         {"commission": second_fills[0].commission,
                                          "stamp_tax": second_fills[0].stamp_tax,
                                          "transfer_fee": second_fills[0].transfer_fee}, DAY2),
                        _normalized_fill("sell-1", "SELL", 100, 10.3,
                                         {"commission": second_fills[1].commission,
                                          "stamp_tax": second_fills[1].stamp_tax,
                                          "transfer_fee": second_fills[1].transfer_fee}, DAY2)])]
    forge_rows = [
        _normalized_row(DAY1, "d1", 100_000.0, forge_day1_cash,
                       100_000.0, day1_nav_forge, 100, 0,
                       [{"order_id": "buy-1", "symbol": SYMBOL, "side": "BUY",
                         "qty": 200, "status": "PARTIALLY_FILLED"}],
                       [_normalized_fill("buy-1", "BUY", 100, 10.0, forge_buy_day1, DAY1)],
                       [{"symbol": SYMBOL, "side": "SELL", "qty": 100,
                         "reason": "t1_unavailable"}]),
        _normalized_row(DAY2, "d2", forge_day1_cash,
                       float(ledger.cash), day1_nav_forge, day2_nav_forge,
                       ledger.position(SYMBOL).quantity, ledger.position(SYMBOL).sellable_quantity,
                       [{"order_id": "buy-1", "symbol": SYMBOL, "side": "BUY",
                         "qty": 200, "status": "FILLED"},
                        {"order_id": "sell-1", "symbol": SYMBOL, "side": "SELL",
                         "qty": 100, "status": "FILLED"}],
                       [_normalized_fill("buy-1", "BUY", 100, 10.2, forge_buy_day2, DAY2),
                        _normalized_fill("sell-1", "SELL", 100, 10.3, forge_sell_day2, DAY2)])]

    # Persist both engines' normalized daily records as actual JSONL artifacts,
    # then compare those files through the production replay comparator.
    forge_jsonl, atropos_jsonl = tmp_path / "forge.jsonl", tmp_path / "atropos.jsonl"
    forge_jsonl.write_text("".join(json.dumps(row) + "\n" for row in forge_rows), encoding="utf-8")
    atropos_jsonl.write_text("".join(json.dumps(row) + "\n" for row in atropos_rows), encoding="utf-8")
    report = compare_replays(load_jsonl(forge_jsonl), load_jsonl(atropos_jsonl))
    assert report["status"] == "PASS", report["discrepancies"]
