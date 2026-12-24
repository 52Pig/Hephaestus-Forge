"""Build missing daily KPL constituent bars from saved one-minute snapshots."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


def code6(value: object) -> str:
    return str(value).split(".")[0].strip().zfill(6)


def aggregate_intraday(code: str, payload: dict, date: str):
    bars = payload.get("d", [])
    if not isinstance(bars, list) or len(bars) < 100:
        return None
    clean = []
    for bar in bars:
        if not isinstance(bar, list) or len(bar) < 7:
            continue
        if str(bar[0])[:8] != date:
            continue
        try:
            op, close, high, low = (float(bar[i]) for i in (1, 2, 3, 4))
            volume, amount = float(bar[5]), float(bar[6])
        except (TypeError, ValueError):
            continue
        if not all(pd.notna(x) for x in (op, close, high, low, volume, amount)):
            continue
        if min(op, close, high, low) <= 0 or volume < 0 or amount < 0:
            continue
        clean.append((op, close, high, low, volume, amount))
    if len(clean) < 100:
        return None
    return {
        "date": date,
        "code": code6(code),
        "open": clean[0][0],
        "high": max(x[2] for x in clean),
        "low": min(x[3] for x in clean),
        "close": clean[-1][1],
        "amount": sum(x[5] for x in clean),
        "volume": sum(x[4] for x in clean),
        "minute_bars": len(clean),
    }


def run(args: argparse.Namespace) -> dict:
    mapping = pd.read_csv(args.mapping, encoding="utf-8-sig", dtype=str)
    if len(mapping.columns) < 4:
        raise ValueError("KPL mapping must include a stock-code column in position 4")
    code_col = mapping.columns[3]
    wanted = set(mapping[code_col].dropna().map(code6))

    calendar_file = args.price_dir / "000001.csv"
    daily = pd.read_csv(calendar_file, usecols=["date"], dtype=str)
    existing_dates = set(daily.date.str.replace("-", "", regex=False))
    source_files = []
    for path in sorted(args.minute_dir.glob("hs_quant_base_*.json")):
        match = re.fullmatch(r"hs_quant_base_(\d{8})\.json", path.name)
        if not match:
            continue
        date = match.group(1)
        if args.start_date <= date <= args.end_date and date not in existing_dates:
            source_files.append((date, path))
    if not source_files:
        raise ValueError("No missing price dates were found in the minute-data source.")

    rows = []
    per_date = []
    for date, path in source_files:
        found = 0
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                if not isinstance(record, dict) or len(record) != 1:
                    continue
                code, payload = next(iter(record.items()))
                normalized = code6(code)
                if normalized not in wanted or not isinstance(payload, dict):
                    continue
                bar = aggregate_intraday(normalized, payload, date)
                if bar is not None:
                    rows.append(bar)
                    found += 1
        per_date.append({"date": date, "mapped_stocks_with_bars": found})
        print(f"{date}: aggregated {found} mapped stocks", flush=True)

    frame = pd.DataFrame(rows).sort_values(["date", "code"])
    if frame.empty:
        raise ValueError("The minute files contained no valid mapped-stock bars.")
    if frame.duplicated(["date", "code"]).any():
        raise ValueError("Duplicate date/code bars were found in the minute source.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False, encoding="utf-8-sig")

    source_dates = [date for date, _ in source_files]
    report = {
        "supplement_file": str(args.output),
        "date_start": source_dates[0],
        "date_end": source_dates[-1],
        "missing_dates_filled": len(source_dates),
        "mapped_stocks": len(wanted),
        "daily_rows": len(frame),
        "per_date": per_date,
        "aggregation": {
            "open": "first valid minute open",
            "high": "maximum minute high",
            "low": "minimum minute low",
            "close": "last valid minute close",
            "amount": "sum of minute amounts",
            "volume": "sum of minute volumes",
            "minimum_minute_bars": 100,
        },
    }
    report_path = args.output.with_suffix(".summary.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_date"},
                     ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--price-dir", type=Path, default=Path(r"D:\tool\dataset\csv_data"))
    parser.add_argument("--mapping", type=Path,
                        default=Path(r"D:\tool\dataset\kpl_all_sector_stocks_details.csv"))
    parser.add_argument("--minute-dir", type=Path, default=Path(r"D:\tool\dataset\quant_data"))
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/outputs/kpl_theme_price_supplement_2025/prices.csv"))
    parser.add_argument("--start-date", default="20170101")
    parser.add_argument("--end-date", default="20260731")
    run(parser.parse_args())
