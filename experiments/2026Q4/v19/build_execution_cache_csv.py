"""Build an execution cache from per-symbol daily OHLCV CSV files."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def limit_ratio(code: str) -> float | None:
    """Return board limit ratio; ST/new-listing status needs external metadata."""
    normalized = code.upper().split(".")[0]
    if normalized.startswith(("300", "301", "688")):
        return 0.20
    if normalized.startswith(("8", "4", "92")):
        return 0.30
    return 0.10


def load_status(path: Path | None) -> dict[tuple[str, str], dict]:
    if path is None or not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return {(str(row["date"]).replace("-", ""), str(row["code"])): row
                for row in csv.DictReader(fh)}


def build(source_dir: Path, output: Path, status_file: Path | None = None) -> None:
    statuses = load_status(status_file)
    days: dict[str, dict[str, tuple[float, ...]]] = defaultdict(dict)
    for source in sorted(source_dir.glob("*.csv")):
        code = source.stem
        with source.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            header = [str(x).strip().lower() for x in (reader.fieldnames or [])]
            index = {name: header.index(name) for name in ("date", "open", "high", "low", "close", "volume", "amount")}
            rows = list(reader)
        previous_close = None
        for row in rows:
            try:
                date = str(row["date"]).replace("-", "")
                values = tuple(float(row[name] or 0) for name in ("open", "high", "low", "close", "volume", "amount"))
            except (KeyError, TypeError, ValueError):
                continue
            status = statuses.get((date, code), {})
            custom_ratio = status.get("limit_ratio", "")
            ratio = float(custom_ratio) if custom_ratio else limit_ratio(code)
            limit_up = round(previous_close * (1 + ratio), 2) if previous_close and ratio else 0.0
            limit_down = round(previous_close * (1 - ratio), 2) if previous_close and ratio else 0.0
            days[date][code] = values + (limit_up, limit_down)
            previous_close = values[3]
    fields = ("open", "close", "high", "low", "volume", "amount", "limit_up", "limit_down")
    for field in fields:
        (output / field).mkdir(parents=True, exist_ok=True)
    dates = sorted(days)
    for date in dates:
        codes = sorted(days[date])
        for i, field in enumerate(fields):
            np.save(output / field / f"{date}.npy", np.asarray([days[date][c][i] for c in codes], dtype=np.float64))
        (output / f"{date}_codes.json").write_text(json.dumps(codes), encoding="utf-8")
    (output / "dates.json").write_text(json.dumps(dates), encoding="utf-8")
    (output / "README.json").write_text(json.dumps({
        "source": "daily_csv",
        "limit_rule": {"main_board": "10%", "创业板/科创板": "20%", "北交所": "30%"},
        "unknown_status": ["ST", "new_listing", "suspension", "special treatment"],
        "production_requirement": "join exchange security master and daily status before trading",
        "status_file": str(status_file) if status_file else None
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--status-file", type=Path, help="CSV columns: date,code,suspended,st,limit_ratio")
    args = parser.parse_args()
    build(args.source_dir, args.output_dir, args.status_file)
