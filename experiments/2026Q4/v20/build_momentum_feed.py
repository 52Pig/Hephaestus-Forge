"""Build a point-in-time momentum score feed from the execution cache."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

import numpy as np


def _dates(cache: Path) -> list[str]:
    return sorted(json.loads((cache / "dates.json").read_text(encoding="utf-8")))


def iter_scores(cache: Path, lookback: int = 20, contrarian: bool = False,
                min_open_amount: float = 0.0) -> Iterator[dict]:
    """Yield one day at a time; no future date is opened."""
    dates = _dates(cache)
    if lookback <= 0 or lookback >= len(dates):
        raise ValueError("lookback must be between 1 and the number of dates")
    for index in range(lookback, len(dates)):
        date = dates[index]
        reference_date = dates[index - lookback]
        codes = json.loads((cache / f"{date}_codes.json").read_text(encoding="utf-8"))
        reference_codes = json.loads((cache / f"{reference_date}_codes.json").read_text(encoding="utf-8"))
        current = np.asarray(np.load(cache / "close" / f"{date}.npy", mmap_mode="r"), dtype=np.float64)
        previous = np.asarray(np.load(cache / "close" / f"{reference_date}.npy", mmap_mode="r"), dtype=np.float64)
        open_volume = np.asarray(np.load(cache / "open_volume" / f"{date}.npy", mmap_mode="r"), dtype=np.float64)
        previous_by_code = {str(code): float(value) for code, value in zip(reference_codes, previous)}
        scores, valid_codes = [], []
        for code, price, volume in zip(codes, current, open_volume):
            base = previous_by_code.get(str(code))
            if base is None or not np.isfinite(price) or not np.isfinite(base) or base <= 0 or price <= 0:
                continue
            if not np.isfinite(volume) or price * volume < min_open_amount:
                continue
            valid_codes.append(code)
            score = float(price / base - 1.0)
            scores.append(-score if contrarian else score)
        yield {"date": date, "lookback": lookback, "codes": valid_codes, "scores": scores}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lookback", type=int, default=20)
    parser.add_argument("--contrarian", action="store_true")
    parser.add_argument("--min-open-amount", type=float, default=0.0)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in iter_scores(args.cache, args.lookback, args.contrarian, args.min_open_amount):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
