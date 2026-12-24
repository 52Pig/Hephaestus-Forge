"""Build a leakage-safe momentum/volatility/liquidity score feed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from ranking_baseline import composite_score


def build(cache: Path, output: Path, lookback: int = 20, max_days: int | None = None) -> int:
    dates = sorted(json.loads((cache / "dates.json").read_text(encoding="utf-8")))
    if lookback <= 1 or lookback >= len(dates):
        raise ValueError("lookback must be between 2 and the number of dates")
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output.open("w", encoding="utf-8") as target:
        for index in range(lookback, len(dates)):
            date, old_date = dates[index], dates[index - lookback]
            short_date, medium_date = dates[index - min(5, lookback)], dates[index - min(10, lookback)]
            codes = json.loads((cache / f"{date}_codes.json").read_text(encoding="utf-8"))
            old_codes = json.loads((cache / f"{old_date}_codes.json").read_text(encoding="utf-8"))
            close = np.asarray(np.load(cache / "close" / f"{date}.npy", mmap_mode="r"), dtype=float)
            old_close = np.asarray(np.load(cache / "close" / f"{old_date}.npy", mmap_mode="r"), dtype=float)
            short_close = np.asarray(np.load(cache / "close" / f"{short_date}.npy", mmap_mode="r"), dtype=float)
            medium_close = np.asarray(np.load(cache / "close" / f"{medium_date}.npy", mmap_mode="r"), dtype=float)
            volume = np.asarray(np.load(cache / "open_volume" / f"{date}.npy", mmap_mode="r"), dtype=float)
            old_by_code = {str(code): float(price) for code, price in zip(old_codes, old_close)}
            short_codes = json.loads((cache / f"{short_date}_codes.json").read_text(encoding="utf-8"))
            medium_codes = json.loads((cache / f"{medium_date}_codes.json").read_text(encoding="utf-8"))
            short_by_code = {str(code): float(price) for code, price in zip(short_codes, short_close)}
            medium_by_code = {str(code): float(price) for code, price in zip(medium_codes, medium_close)}
            momentum, volatility, liquidity, return_5, return_10, valid_codes = [], [], [], [], [], []
            for code, price, volume_value in zip(codes, close, volume):
                base = old_by_code.get(str(code))
                if base is None or not np.isfinite(price) or not np.isfinite(base) or base <= 0 or price <= 0:
                    continue
                if not np.isfinite(volume_value) or volume_value <= 0:
                    continue
                ret = float(price / base - 1.0)
                valid_codes.append(code)
                momentum.append(ret)
                volatility.append(abs(ret))
                liquidity.append(float(price * volume_value))
                return_5.append(float(price / short_by_code.get(str(code), base) - 1.0))
                return_10.append(float(price / medium_by_code.get(str(code), base) - 1.0))
            if valid_codes:
                scores = composite_score(momentum, volatility, liquidity, [True] * len(valid_codes))
                target.write(json.dumps({"date": date, "lookback": lookback,
                                         "codes": valid_codes, "scores": scores.tolist(),
                                         "features": {"momentum": momentum,
                                                      "volatility": volatility,
                                                      "liquidity": liquidity,
                                                      "return_5": return_5,
                                                      "return_10": return_10}},
                                        ensure_ascii=False) + "\n")
                written += 1
            if max_days and written >= max_days:
                break
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lookback", type=int, default=20)
    parser.add_argument("--max-days", type=int)
    args = parser.parse_args()
    print(json.dumps({"days": build(args.cache, args.output, args.lookback, args.max_days)}))


if __name__ == "__main__":
    main()
