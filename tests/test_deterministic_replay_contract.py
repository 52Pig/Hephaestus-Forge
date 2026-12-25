import json
from pathlib import Path

from src.position_manage.environment.rl_ledger import AccountLedger, LedgerFill, OrderFeeAccumulator
from scripts.position_manage.compare_rl_replays import compare_replays


def _row(decision_id, trade_date, cash_before, cash_after, qty, sellable,
         nav_before, nav_after, *, fills=None, blocked=None):
    return {
        "trade_date": trade_date,
        "decision_id": decision_id,
        "actual_cash_before": cash_before,
        "actual_cash_after": cash_after,
        "nav_before": nav_before,
        "nav_after": nav_after,
        "actual_positions_after": {
            "600000.SH": {"quantity": qty, "sellable_quantity": sellable}
        } if qty else {},
        "t1_blocked": blocked or [],
        "orders": [],
        "fills": fills or [],
    }


def test_minimal_raw_ledger_path_and_replay_comparator():
    ledger = AccountLedger(100_000)
    fees = OrderFeeAccumulator()
    buy_fee = fees.quote("buy-1", "buy-1-fill", "BUY", 10, 100)
    first_fill = LedgerFill(
        "buy-1-fill", "buy-1", "600000.SH", "BUY", 100, 10,
        buy_fee.commission, buy_fee.stamp_tax, buy_fee.transfer_fee,
        "2026-01-05")
    assert ledger.apply_fill(first_fill)
    assert not ledger.apply_fill(first_fill)
    fees.record("buy-1", "buy-1-fill", "BUY", 10, 100, buy_fee)
    t1_blocked = ledger.position("600000.SH").quantity - ledger.position("600000.SH").sellable_quantity
    first_nav = float(ledger.nav({"600000.SH": 10}))
    first = _row("d1", "2026-01-05", 100_000, float(ledger.cash), 100, 0,
                  100_000, first_nav,
                  fills=[{"order_id": "buy-1", "symbol": "600000.SH", "side": "BUY",
                           "qty": 100, "price": 10, "reference_price": 10,
                           "commission": buy_fee.commission,
                           "stamp_tax": buy_fee.stamp_tax, "transfer_fee": buy_fee.transfer_fee,
                           "fee": float(buy_fee.commission + buy_fee.stamp_tax + buy_fee.transfer_fee),
                           "slippage_cost": 0,
                           "fill_time": "2026-01-05T09:30:00"}],
                  blocked=[{"symbol": "600000.SH", "side": "SELL", "qty": t1_blocked,
                            "reason": "t1_unavailable"}])

    ledger.settle("2026-01-06")
    second_buy_fee = fees.quote("buy-1", "buy-1-fill-2", "BUY", 10.2, 100)
    ledger.apply_fill(LedgerFill(
        "buy-1-fill-2", "buy-1", "600000.SH", "BUY", 100, 10.2,
        second_buy_fee.commission, second_buy_fee.stamp_tax,
        second_buy_fee.transfer_fee, "2026-01-06"))
    fees.record("buy-1", "buy-1-fill-2", "BUY", 10.2, 100, second_buy_fee)
    cash_before_sell = float(ledger.cash)
    sell_fee = fees.quote("sell-1", "sell-1-fill", "SELL", 10.3, 100)
    ledger.apply_fill(LedgerFill(
        "sell-1-fill", "sell-1", "600000.SH", "SELL", 100, 10.3,
        sell_fee.commission, sell_fee.stamp_tax, sell_fee.transfer_fee,
        "2026-01-06"))
    fees.record("sell-1", "sell-1-fill", "SELL", 10.3, 100, sell_fee)
    second_nav = float(ledger.nav({"600000.SH": 10.2}))
    second = _row("d2", "2026-01-06", cash_before_sell, float(ledger.cash), 100, 0,
                   first_nav, second_nav,
                   fills=[{"order_id": "buy-1", "symbol": "600000.SH", "side": "BUY",
                           "qty": 100, "price": 10.2, "reference_price": 10.2,
                           "commission": second_buy_fee.commission,
                           "stamp_tax": second_buy_fee.stamp_tax,
                           "transfer_fee": second_buy_fee.transfer_fee,
                           "fee": float(second_buy_fee.commission + second_buy_fee.stamp_tax + second_buy_fee.transfer_fee),
                           "slippage_cost": 0,
                           "fill_time": "2026-01-06T09:30:00"},
                          {"order_id": "sell-1", "symbol": "600000.SH", "side": "SELL",
                           "qty": 100, "price": 10.3, "reference_price": 10.3,
                           "commission": sell_fee.commission,
                           "stamp_tax": sell_fee.stamp_tax, "transfer_fee": sell_fee.transfer_fee,
                           "fee": float(sell_fee.commission + sell_fee.stamp_tax + sell_fee.transfer_fee),
                           "slippage_cost": 0,
                           "fill_time": "2026-01-06T09:30:00"}])

    report = compare_replays([first, second], [first, second])
    assert report["status"] == "PASS"
    assert report["discrepancy_count"] == 0
    changed = dict(second, nav_after=second["nav_after"] - 1)
    mismatch = compare_replays([first, second], [first, changed])
    assert mismatch["status"] == "FAIL"
    assert any(item.get("path") == "nav_after" for item in mismatch["discrepancies"])
