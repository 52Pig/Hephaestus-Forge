"""Build leakage-safe benchmark score feeds from the same execution cache."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def build(cache: Path, output: Path, benchmark: str, lookback: int = 20,
          max_days: int | None = None) -> int:
    """Write cash, market, momentum, contrarian or low-volatility scores."""
    if benchmark not in {"market", "momentum", "contrarian", "low_volatility",
                         "low_volatility_liquid", "cash"}:
        raise ValueError("unsupported benchmark")
    dates = sorted(json.loads((cache / "dates.json").read_text(encoding="utf-8")))
    if lookback <= 0 or lookback >= len(dates):
        raise ValueError("lookback must be between 1 and the number of dates")
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output.open("w", encoding="utf-8") as target:
        start_index = 0 if benchmark == "cash" else lookback
        for index in range(start_index, len(dates) - 1):
            date = dates[index]
            next_date = dates[index + 1]
            codes = json.loads((cache / f"{date}_codes.json").read_text(encoding="utf-8"))
            close = np.asarray(np.load(cache / "close" / f"{date}.npy", mmap_mode="r"), dtype=float)
            if benchmark == "cash":
                pairs = []
            else:
                old_codes = json.loads((cache / f"{dates[index - lookback]}_codes.json").read_text(encoding="utf-8"))
                old_close = np.asarray(np.load(cache / "close" / f"{dates[index - lookback]}.npy", mmap_mode="r"), dtype=float)
                old_map = {str(code): float(value) for code, value in zip(old_codes, old_close)}
                pairs = [(code, float(price) / old_map[str(code)] - 1.0)
                         for code, price in zip(codes, close)
                         if str(code) in old_map and np.isfinite(price) and price > 0
                         and np.isfinite(old_map[str(code)]) and old_map[str(code)] > 0]
            if benchmark == "market" and pairs:
                score = float(np.median([value for _, value in pairs]))
                pairs = [(code, score) for code, _ in pairs]
            elif benchmark == "contrarian":
                pairs = [(code, -value) for code, value in pairs]
            elif benchmark in {"low_volatility", "low_volatility_liquid"}:
                # Rank by realized volatility from dates strictly before T.
                history = {}
                for hist_index in range(index - lookback + 1, index + 1):
                    hist_codes = json.loads((cache / f"{dates[hist_index]}_codes.json").read_text(encoding="utf-8"))
                    hist_close = np.asarray(np.load(cache / "close" / f"{dates[hist_index]}.npy", mmap_mode="r"), dtype=float)
                    for hist_code, hist_price in zip(hist_codes, hist_close):
                        if np.isfinite(hist_price) and hist_price > 0:
                            history.setdefault(str(hist_code), []).append(float(hist_price))
                pairs = [(code, -float(np.std(np.diff(np.log(history[str(code)])))))
                         for code, _ in pairs if len(history.get(str(code), [])) >= 2]
                if benchmark == "low_volatility_liquid" and pairs:
                    amount = np.asarray(np.load(cache / "amount" / f"{date}.npy", mmap_mode="r"), dtype=float)
                    amount_by_code = {str(code): float(value) for code, value in zip(codes, amount)}
                    valid = [amount_by_code.get(str(code), 0.0) for code, _ in pairs
                             if np.isfinite(amount_by_code.get(str(code), 0.0))
                             and amount_by_code.get(str(code), 0.0) > 0]
                    threshold = float(np.median(valid)) if valid else 0.0
                    pairs = [(code, score) for code, score in pairs
                             if amount_by_code.get(str(code), 0.0) >= threshold]
            target.write(json.dumps({"date": date, "benchmark": benchmark,
                                     "codes": [code for code, _ in pairs],
                                     "scores": [score for _, score in pairs]},
                                    ensure_ascii=False) + "\n")
            written += 1
            if max_days and written >= max_days:
                break
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--lookback", type=int, default=20)
    parser.add_argument("--max-days", type=int)
    args = parser.parse_args()
    print(json.dumps({"days": build(args.cache, args.output, args.benchmark,
                                     args.lookback, args.max_days)}))


if __name__ == "__main__":
    main()
