"""Add board-default daily price limit arrays to an existing OHLCV cache."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def ratio(code: str) -> float:
    base = code.upper().split(".")[0]
    if base.startswith(("300", "301", "688")):
        return 0.20
    if base.startswith(("4", "8", "92")) or code.upper().endswith((".BJ", ".BJSE")):
        return 0.30
    return 0.10


def add_limits(cache: Path) -> None:
    dates = json.loads((cache / "dates.json").read_text(encoding="utf-8"))
    previous_close: dict[str, float] = {}
    for date in dates:
        codes = json.loads((cache / f"{date}_codes.json").read_text(encoding="utf-8"))
        closes = np.load(cache / "close" / f"{date}.npy", mmap_mode="r")
        ups = np.zeros(len(codes), dtype=np.float64)
        downs = np.zeros(len(codes), dtype=np.float64)
        for i, (code, close) in enumerate(zip(codes, closes)):
            prev = previous_close.get(code, 0.0)
            if prev > 0:
                pct = ratio(code)
                ups[i] = np.floor(prev * (1 + pct) * 100 + 1e-8) / 100
                downs[i] = np.ceil(prev * (1 - pct) * 100 - 1e-8) / 100
            previous_close[code] = float(close)
        np.save(cache / "limit_up" / f"{date}.npy", ups)
        np.save(cache / "limit_down" / f"{date}.npy", downs)
    (cache / "README.json").write_text(json.dumps({
        "source_format": "minute_bar_jsonl",
        "price_limits": "previous close plus board default: main 10%, ChiNext/STAR 20%, Beijing 30%",
        "unmodeled_status": ["ST", "new_listing_exemptions", "suspension metadata", "queue depth"],
        "use": "research backtest only until daily security status and queue data are joined"
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    add_limits(parser.parse_args().cache)
