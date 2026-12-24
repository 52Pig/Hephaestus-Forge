"""Build per-date execution arrays from daily minute-bar JSON files.

The input format is the existing project format: one JSON object per line,
``{"000001.SZ": {"d": [[timestamp, open, close, high, low, volume, amount], ...]}}``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from trading_rules import price_limits


def parse_day(source: Path) -> dict[str, tuple[float, float, float, float, float, float, float]]:
    result = {}
    with source.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            code, payload = next(iter(row.items()))
            bars = payload.get("d", [])
            if not bars:
                continue
            first, last = bars[0], bars[-1]
            values = [float(x or 0.0) for x in last]
            opens = float(first[1] or 0.0)
            highs = max(float(x[3] or 0.0) for x in bars)
            positive_lows = [float(x[4] or 0.0) for x in bars if float(x[4] or 0.0) > 0]
            lows = min(positive_lows) if positive_lows else 0.0
            volume = sum(float(x[5] or 0.0) for x in bars)
            amount = sum(float(x[6] or 0.0) for x in bars)
            open_volume = float(first[5] or 0.0)
            result[code] = (opens, values[2], highs, lows, volume, amount, open_volume)
    return result


def build(source_files: list[Path], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fields = ("open", "close", "high", "low", "volume", "amount", "open_volume", "limit_up", "limit_down")
    for field in fields:
        (output / field).mkdir(exist_ok=True)
    dates = []
    previous_close: dict[str, float] = {}
    for source in sorted(source_files):
        date = source.stem.replace("hs_quant_base_", "")
        day = parse_day(source)
        if not day:
            continue
        dates.append(date)
        codes = sorted(day)
        enriched = {}
        for code in codes:
            row = list(day[code])
            limits = price_limits(code, previous_close.get(code, 0.0))
            row.extend((limits.limit_up or 0.0, limits.limit_down or 0.0))
            enriched[code] = tuple(row)
            previous_close[code] = row[1]
        for field_index, field in enumerate(fields):
            values = np.asarray([enriched[code][field_index] for code in codes], dtype=np.float64)
            np.save(output / field / f"{date}.npy", values)
        (output / f"{date}_codes.json").write_text(json.dumps(codes), encoding="utf-8")
    (output / "dates.json").write_text(json.dumps(sorted(dates)), encoding="utf-8")
    (output / "README.json").write_text(json.dumps({
        "fields": list(fields), "source_format": "minute_bar_jsonl",
        "limit_prices": "calculated from previous close and board defaults; ST/new-listing metadata unavailable",
        "suspended": "missing code means unavailable"
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    files = list(Path(args.source_dir).rglob("*.json"))
    build(files, Path(args.output_dir))
