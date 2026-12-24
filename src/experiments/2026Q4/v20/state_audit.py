"""Validate daily portfolio state invariants after a backtest."""
from __future__ import annotations

import json
from pathlib import Path


def audit_report(path: Path, lot_size: int = 100, tolerance: float = 1e-6,
                 max_stale_trading_days: int = 20) -> dict:
    if max_stale_trading_days < 0:
        raise ValueError("max_stale_trading_days must be non-negative")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "daily" in payload:
        rows = payload["daily"]
    elif isinstance(payload, list):
        rows = payload
    else:
        return {"rows": 0, "errors": ["report has no daily state rows"], "passed": False}
    errors: list[str] = []
    date_indices = {str(row.get("date", "")): index for index, row in enumerate(rows)}
    stale_mark_observations = 0
    unknown_mark_dates = 0
    max_mark_age_trading_days = 0
    stale_examples: list[str] = []
    report_summary = payload.get("summary", {}) if isinstance(payload, dict) else {}
    haircut_days = report_summary.get("stale_mark_haircut_days")
    previous_date = ""
    for index, row in enumerate(rows):
        date = str(row.get("date", ""))
        if date <= previous_date:
            errors.append(f"row {index}: dates are not strictly increasing")
        previous_date = date
        cash = float(row.get("cash", 0.0))
        value = float(row.get("value", 0.0))
        positions_value = float(row.get("positions_value", 0.0))
        if cash < -tolerance:
            errors.append(f"row {index}: negative cash {cash}")
        if abs(value - cash - positions_value) > max(tolerance, abs(value) * 1e-8):
            errors.append(f"row {index}: asset identity mismatch")
        for code, quantity in row.get("positions", {}).items():
            if int(quantity) < 0 or int(quantity) % lot_size:
                errors.append(f"row {index}: invalid lot quantity for {code}")
            trade_dates = row.get("last_trade_dates") or row.get("mark_dates", {})
            mark_date = trade_dates.get(code)
            if int(quantity) > 0 and trade_dates and not mark_date:
                errors.append(f"row {index}: missing mark date for {code}")
                continue
            if int(quantity) <= 0 or not mark_date:
                continue
            mark_index = date_indices.get(str(mark_date))
            if mark_index is None:
                unknown_mark_dates += 1
                if len(stale_examples) < 20:
                    stale_examples.append(f"row {index}: last trade date {mark_date} for {code} is outside report")
                continue
            age = index - mark_index
            max_mark_age_trading_days = max(max_mark_age_trading_days, age)
            haircut_codes = set(row.get("stale_haircut_codes", []))
            is_explicitly_haircut = code in haircut_codes
            if age > max_stale_trading_days and not is_explicitly_haircut:
                stale_mark_observations += 1
                if len(stale_examples) < 20:
                    stale_examples.append(f"row {index}: {code} last traded {age} sessions ago ({mark_date})")
            if (is_explicitly_haircut and haircut_days is not None
                    and age < int(haircut_days)):
                errors.append(f"row {index}: {code} marked haircut before configured age")
    if stale_mark_observations:
        errors.append(
            f"{stale_mark_observations} position-day observations exceed the "
            f"{max_stale_trading_days}-session mark-age limit"
        )
    if unknown_mark_dates:
        errors.append(f"{unknown_mark_dates} position-day observations have last trade dates outside the report")
    errors.extend(stale_examples)
    return {"rows": len(rows), "errors": errors, "passed": not errors,
            "max_stale_trading_days": max_stale_trading_days,
            "stale_mark_observations": stale_mark_observations,
            "unknown_mark_dates": unknown_mark_dates,
            "max_mark_age_trading_days": max_mark_age_trading_days,
            "stale_examples": stale_examples}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--max-stale-trading-days", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(audit_report(args.report,
                                  max_stale_trading_days=args.max_stale_trading_days),
                     ensure_ascii=False, indent=2))
