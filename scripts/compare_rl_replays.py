"""Compare deterministic Forge and Atropos daily replay exports (JSON Lines).

This audit compares decision/account state, orders, fills, pending/blocked
execution state, account events, and risk metrics. The daily-record schema has
no fill_id, so fills are paired by order/time/symbol/side and then compared as
a multiset instead of being silently overwritten in an ID-indexed dictionary.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


MONEY_FIELDS = {
    "actual_cash_after", "actual_cash_before", "available_cash_after",
    "available_cash_before", "frozen_cash_after", "frozen_cash_before",
    "other_assets_after", "other_assets_before", "other_liabilities_after",
    "other_liabilities_before", "nav_after", "nav_before", "nav_reference_before",
    "submitted_buy_notional", "submitted_sell_notional", "active_buy_notional",
    "active_sell_notional", "filled_buy_notional", "filled_sell_notional",
    "trailing_adv_notional_by_symbol", "commission", "stamp_tax", "transfer_fee",
    "fee", "slippage_cost", "market_value",
}
PRICE_FIELDS = {"price", "reference_price", "limit_price", "mark_price",
                "notional_reference_price"}
ORDER_NUMERIC_FIELDS = ("qty", "filled_qty_before", "submitted_qty_today",
                        "notional_reference_price", "limit_price")
FILL_NUMERIC_FIELDS = ("qty", "price", "reference_price", "commission",
                       "stamp_tax", "transfer_fee", "fee", "slippage_cost")
ORDER_TEXT_FIELDS = ("client_order_id", "submitted_at", "symbol", "side", "price_type", "status",
                     "notional_reference_time")
FILL_TEXT_FIELDS = ("symbol", "side", "fill_time")
ACCOUNT_FIELDS = ("actual_cash_before", "actual_cash_after", "available_cash_before",
                  "available_cash_after", "frozen_cash_before", "frozen_cash_after",
                  "other_assets_before", "other_assets_after", "other_liabilities_before",
                  "other_liabilities_after", "nav_before", "nav_after", "nav_reference_before",
                  "reward_nav_return", "reward_log_return", "reward_cost_adjusted",
                  "reward_penalty", "reward_total")
STRUCTURED_FIELDS = ("actual_positions_before", "actual_positions_after", "t1_blocked",
                     "limit_blocked", "unfilled", "deferred", "account_events",
                     "execution_risk_metrics")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_no}: each row must be an object")
            rows.append(item)
    return rows


def _key(row: Mapping[str, Any]) -> tuple[str, str]:
    date, decision = str(row.get("trade_date", "")), str(row.get("decision_id", ""))
    if not date or not decision:
        raise ValueError("each replay row requires trade_date and decision_id")
    return date, decision


def _index_rows(rows: Sequence[Mapping[str, Any]], source: str,
                errors: list[dict[str, Any]]) -> dict[tuple[str, str], Mapping[str, Any]]:
    indexed: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in rows:
        key = _key(row)
        if key in indexed:
            errors.append({"kind": "duplicate_decision", "source": source, "key": list(key)})
        else:
            indexed[key] = row
    return indexed


def _number_equal(a: Any, b: Any, path: str, money_tolerance: float,
                  price_tolerance: float) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return a == b
    if not math.isfinite(float(a)) or not math.isfinite(float(b)):
        return False
    leaf = path.rsplit(".", 1)[-1]
    tolerance = price_tolerance if leaf in PRICE_FIELDS else money_tolerance if leaf in MONEY_FIELDS else 0.0
    # Add one ULP at the magnitude being compared.  Binary floats cannot
    # represent common cent amounts exactly (for example 90000.00-89999.99),
    # and strict comparison can otherwise reject a value exactly at tolerance.
    rounding_slack = max(math.ulp(float(a)), math.ulp(float(b)))
    return abs(float(a) - float(b)) <= tolerance + rounding_slack


def _compare_value(a: Any, b: Any, path: str, key: tuple[str, str],
                   errors: list[dict[str, Any]], money_tolerance: float,
                   price_tolerance: float) -> None:
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        for name in sorted(a.keys() - b.keys()):
            errors.append({"kind": "missing_value", "key": list(key), "path": f"{path}.{name}", "source": "atropos"})
        for name in sorted(b.keys() - a.keys()):
            errors.append({"kind": "missing_value", "key": list(key), "path": f"{path}.{name}", "source": "forge"})
        for name in sorted(a.keys() & b.keys()):
            _compare_value(a[name], b[name], f"{path}.{name}", key, errors,
                           money_tolerance, price_tolerance)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            errors.append({"kind": "collection_length_mismatch", "key": list(key), "path": path,
                           "forge_count": len(a), "atropos_count": len(b)})
        for i, (left, right) in enumerate(zip(a, b)):
            _compare_value(left, right, f"{path}[{i}]", key, errors,
                           money_tolerance, price_tolerance)
        return
    if not _number_equal(a, b, path, money_tolerance, price_tolerance):
        errors.append({"kind": "value_mismatch", "key": list(key), "path": path,
                       "forge": a, "atropos": b})


def _by_id(items: Any, id_field: str, context: str,
           errors: list[dict[str, Any]]) -> dict[str, Mapping[str, Any]]:
    if not isinstance(items, list):
        errors.append({"kind": "invalid_collection", "context": context})
        return {}
    indexed: dict[str, Mapping[str, Any]] = {}
    for item in items:
        if not isinstance(item, Mapping):
            errors.append({"kind": "invalid_item", "context": context})
            continue
        identity = str(item.get(id_field, ""))
        if not identity:
            errors.append({"kind": "missing_id", "context": context, "field": id_field})
        elif identity in indexed:
            errors.append({"kind": "duplicate_id", "context": context, "id": identity})
        else:
            indexed[identity] = item
    return indexed


def _compare_orders(left: Any, right: Any, key: tuple[str, str], errors: list[dict[str, Any]],
                    money_tolerance: float, price_tolerance: float) -> None:
    li = _by_id(left, "order_id", f"forge:{key}:orders", errors)
    ri = _by_id(right, "order_id", f"atropos:{key}:orders", errors)
    for oid in sorted(li.keys() - ri.keys()):
        errors.append({"kind": "missing_atropos_order", "key": list(key), "order_id": oid})
    for oid in sorted(ri.keys() - li.keys()):
        errors.append({"kind": "missing_forge_order", "key": list(key), "order_id": oid})
    for oid in sorted(li.keys() & ri.keys()):
        a, b = li[oid], ri[oid]
        for field in ORDER_TEXT_FIELDS:
            if field in a or field in b:
                if a.get(field) != b.get(field):
                    errors.append({"kind": "order_field_mismatch", "key": list(key), "order_id": oid,
                                   "field": field, "forge": a.get(field), "atropos": b.get(field)})
        for field in ORDER_NUMERIC_FIELDS:
            if field not in a and field not in b:
                continue
            if field not in a or field not in b:
                errors.append({"kind": "missing_order_value", "key": list(key), "order_id": oid, "field": field})
                continue
            if not _number_equal(a[field], b[field], field, money_tolerance, price_tolerance):
                errors.append({"kind": "order_value_mismatch", "key": list(key), "order_id": oid,
                               "field": field, "forge": a[field], "atropos": b[field]})


def _fill_anchor(fill: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (str(fill.get("order_id", "")), str(fill.get("fill_time", "")),
            str(fill.get("symbol", "")), str(fill.get("side", "")))


def _compare_fills(left: Any, right: Any, key: tuple[str, str], errors: list[dict[str, Any]],
                   money_tolerance: float, price_tolerance: float) -> None:
    if not isinstance(left, list) or not isinstance(right, list):
        errors.append({"kind": "invalid_collection", "key": list(key), "field": "fills"})
        return
    def group(items: list[Any], source: str) -> dict[tuple[str, str, str, str], list[Mapping[str, Any]]]:
        grouped: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
        for item in items:
            if not isinstance(item, Mapping):
                errors.append({"kind": "invalid_item", "key": list(key), "field": f"{source}.fills"})
                continue
            anchor = _fill_anchor(item)
            if not anchor[0] or not anchor[1]:
                errors.append({"kind": "missing_fill_identity", "key": list(key), "source": source,
                               "anchor": list(anchor)})
            grouped[anchor].append(item)
        return grouped
    lg, rg = group(left, "forge"), group(right, "atropos")
    for anchor in sorted(lg.keys() - rg.keys()):
        errors.append({"kind": "missing_atropos_fill", "key": list(key), "anchor": list(anchor), "count": len(lg[anchor])})
    for anchor in sorted(rg.keys() - lg.keys()):
        errors.append({"kind": "missing_forge_fill", "key": list(key), "anchor": list(anchor), "count": len(rg[anchor])})
    for anchor in sorted(lg.keys() & rg.keys()):
        sort_key = lambda item: tuple(str(item.get(field, "")) for field in FILL_NUMERIC_FIELDS)
        a_items, b_items = sorted(lg[anchor], key=sort_key), sorted(rg[anchor], key=sort_key)
        if len(a_items) != len(b_items):
            errors.append({"kind": "fill_count_mismatch", "key": list(key), "anchor": list(anchor),
                           "forge_count": len(a_items), "atropos_count": len(b_items)})
        for index, (a, b) in enumerate(zip(a_items, b_items)):
            fill_ref = {"key": list(key), "anchor": list(anchor), "index": index}
            for field in FILL_TEXT_FIELDS:
                if a.get(field) != b.get(field):
                    errors.append({"kind": "fill_field_mismatch", **fill_ref, "field": field,
                                   "forge": a.get(field), "atropos": b.get(field)})
            for field in FILL_NUMERIC_FIELDS:
                if field not in a or field not in b:
                    errors.append({"kind": "missing_fill_value", **fill_ref, "field": field})
                elif not _number_equal(a[field], b[field], field, money_tolerance, price_tolerance):
                    errors.append({"kind": "fill_value_mismatch", **fill_ref, "field": field,
                                   "forge": a[field], "atropos": b[field]})


def compare_replays(forge: Sequence[Mapping[str, Any]], atropos: Sequence[Mapping[str, Any]],
                    *, money_tolerance: float = 0.01,
                    price_tolerance: float = 0.000001) -> dict[str, Any]:
    """Return a machine-readable comparison and preserve every duplicate/missing row."""
    if money_tolerance < 0 or price_tolerance < 0:
        raise ValueError("comparison tolerances cannot be negative")
    discrepancies: list[dict[str, Any]] = []
    forge_rows = _index_rows(forge, "forge", discrepancies)
    atropos_rows = _index_rows(atropos, "atropos", discrepancies)
    for key in sorted(forge_rows.keys() - atropos_rows.keys()):
        discrepancies.append({"kind": "missing_atropos_decision", "key": list(key)})
    for key in sorted(atropos_rows.keys() - forge_rows.keys()):
        discrepancies.append({"kind": "missing_forge_decision", "key": list(key)})

    compared = 0
    for key in sorted(forge_rows.keys() & atropos_rows.keys()):
        compared += 1
        left, right = forge_rows[key], atropos_rows[key]
        for field in ACCOUNT_FIELDS:
            if field not in left and field not in right:
                continue
            if field not in left or field not in right:
                discrepancies.append({"kind": "missing_account_value", "key": list(key), "field": field,
                                      "source": "forge" if field not in left else "atropos"})
                continue
            _compare_value(left[field], right[field], field, key, discrepancies,
                           money_tolerance, price_tolerance)
        for field in STRUCTURED_FIELDS:
            if field not in left and field not in right:
                continue
            if field not in left or field not in right:
                discrepancies.append({"kind": "missing_structured_value", "key": list(key), "field": field,
                                      "source": "forge" if field not in left else "atropos"})
                continue
            _compare_value(left[field], right[field], field, key, discrepancies,
                           money_tolerance, price_tolerance)
        _compare_orders(left.get("orders", []), right.get("orders", []), key, discrepancies,
                        money_tolerance, price_tolerance)
        _compare_fills(left.get("fills", []), right.get("fills", []), key, discrepancies,
                       money_tolerance, price_tolerance)
    return {"schema_version": "2.0.0", "status": "PASS" if not discrepancies else "FAIL",
            "compared_decisions": compared, "forge_decisions": len(forge_rows),
            "atropos_decisions": len(atropos_rows), "tolerances": {
                "money_cny": money_tolerance, "price_cny": price_tolerance},
            "discrepancy_count": len(discrepancies), "discrepancies": discrepancies}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forge_jsonl")
    parser.add_argument("atropos_jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--money-tolerance", type=float, default=0.01)
    parser.add_argument("--price-tolerance", type=float, default=0.000001)
    args = parser.parse_args()
    report = compare_replays(load_jsonl(args.forge_jsonl), load_jsonl(args.atropos_jsonl),
                             money_tolerance=args.money_tolerance,
                             price_tolerance=args.price_tolerance)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "compared_decisions", "discrepancy_count")},
                     ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
