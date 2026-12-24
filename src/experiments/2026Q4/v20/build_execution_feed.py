"""Join V20 signal scores to next-day executable bars."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


FIELDS = ("open", "close", "high", "low", "amount", "open_volume", "limit_up", "limit_down")


def _market_regime(cache: Path, dates: list[str], signal_date: str,
                   lookback: int = 20) -> dict[str, float]:
    """Compute a point-in-time market regime from T-close and older closes."""
    try:
        index = dates.index(signal_date)
    except ValueError:
        return {}
    if index < lookback:
        return {}
    old_date = dates[index - lookback]
    current_codes = json.loads((cache / f"{signal_date}_codes.json").read_text(encoding="utf-8"))
    old_codes = json.loads((cache / f"{old_date}_codes.json").read_text(encoding="utf-8"))
    current = np.asarray(np.load(cache / "close" / f"{signal_date}.npy", mmap_mode="r"), dtype=float)
    old = np.asarray(np.load(cache / "close" / f"{old_date}.npy", mmap_mode="r"), dtype=float)
    old_by_code = {str(code): float(price) for code, price in zip(old_codes, old)}
    returns = [float(price) / old_by_code[str(code)] - 1.0
               for code, price in zip(current_codes, current)
               if str(code) in old_by_code and np.isfinite(price)
               and np.isfinite(old_by_code[str(code)]) and price > 0
               and old_by_code[str(code)] > 0]
    if not returns:
        return {}
    values = np.asarray(returns, dtype=float)
    return {
        "return_20": float(np.median(values)),
        "breadth_20": float(np.mean(values > 0.0)),
        "dispersion_20": float(np.std(values)),
        "count": int(values.size),
    }


def build(signal_path: Path, cache: Path, output: Path, max_days: int | None = None) -> int:
    dates = sorted(json.loads((cache / "dates.json").read_text(encoding="utf-8")))
    next_date = {left: right for left, right in zip(dates, dates[1:])}
    written = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with signal_path.open(encoding="utf-8") as source, output.open("w", encoding="utf-8") as target:
        for line in source:
            signal = json.loads(line)
            trade_date = next_date.get(signal["date"])
            if trade_date is None:
                continue
            signal_codes = signal["codes"]
            execution_codes = json.loads((cache / f"{trade_date}_codes.json").read_text(encoding="utf-8"))
            positions = {str(code): index for index, code in enumerate(execution_codes)}
            signal_positions = {str(code): index for index, code in enumerate(json.loads(
                (cache / f"{signal['date']}_codes.json").read_text(encoding="utf-8")))}
            signal_close = np.load(cache / "close" / f"{signal['date']}.npy", mmap_mode="r")
            arrays = {field: np.load(cache / field / f"{trade_date}.npy", mmap_mode="r") for field in FIELDS}
            bars, codes, scores = {}, [], []
            for code, score in zip(signal_codes, signal["scores"]):
                signal_index = signal_positions.get(str(code))
                execution_index = positions.get(str(code))
                if signal_index is None:
                    continue
                reference = float(signal_close[signal_index])
                codes.append(code)
                scores.append(float(score))
                if execution_index is None:
                    bars[code] = {"open": reference, "close": reference, "high": reference,
                                  "low": reference, "volume": 0, "amount": 0.0,
                                  "suspended": True, "reference_price": reference,
                                  "buy_queue_empty": False, "sell_queue_empty": False}
                    continue
                i = execution_index
                open_price = float(arrays["open"][i])
                close_price = float(arrays["close"][i])
                limit_up = float(arrays["limit_up"][i]) or None
                limit_down = float(arrays["limit_down"][i]) or None
                # At the T+1 opening auction, only the opening observation is
                # available.  Do not use the same day's close to decide
                # whether an order may be sent; close is reserved for the
                # after-close mark.
                suspended = open_price <= 0
                bars[code] = {"open": open_price, "close": close_price,
                              "high": float(arrays["high"][i]), "low": float(arrays["low"][i]),
                              "volume": 0 if suspended else int(arrays["open_volume"][i]),
                              "amount": 0.0 if suspended else float(arrays["amount"][i]),
                              "limit_up": limit_up, "limit_down": limit_down,
                              "suspended": suspended, "reference_price": reference,
                              "buy_queue_empty": bool(limit_down and open_price <= limit_down),
                              "sell_queue_empty": bool(limit_up and open_price >= limit_up)}
            # Include every executable bar so existing holdings remain markable
            # and sellable even when they leave today's signal universe.
            for code, i in positions.items():
                if code in bars:
                    continue
                open_price = float(arrays["open"][i])
                close_price = float(arrays["close"][i])
                # A positive opening observation is enough to make the bar
                # executable.  A missing/zero close is handled later as a
                # missing end-of-day mark, never as an opening-time signal.
                suspended = open_price <= 0
                mark_price = close_price if close_price > 0 else 0.0
                if suspended and mark_price <= 0:
                    # No observable price exists; the simulator will reject
                    # orders and the portfolio keeps its last valid mark.
                    continue
                previous_index = signal_positions.get(code)
                previous_mark = float(signal_close[previous_index]) if previous_index is not None else None
                limit_up = float(arrays["limit_up"][i]) or None
                limit_down = float(arrays["limit_down"][i]) or None
                bars[execution_codes[i]] = {
                    "open": open_price if open_price > 0 else mark_price,
                    "close": mark_price,
                    "high": float(arrays["high"][i]), "low": float(arrays["low"][i]),
                    "volume": 0 if suspended else int(arrays["open_volume"][i]),
                    "amount": 0.0 if suspended else float(arrays["amount"][i]),
                    "limit_up": limit_up,
                    "limit_down": limit_down,
                    "suspended": suspended,
                    "reference_price": previous_mark,
                    "buy_queue_empty": bool(limit_down and open_price <= limit_down),
                    "sell_queue_empty": bool(limit_up and open_price >= limit_up)}
            market_regime = signal.get("market_regime")
            if not isinstance(market_regime, dict):
                market_regime = _market_regime(cache, dates, signal["date"])
            target.write(json.dumps({"date": trade_date, "signal_date": signal["date"],
                                     "codes": codes, "scores": scores, "bars": bars,
                                     "market_regime": market_regime},
                                    ensure_ascii=False) + "\n")
            written += 1
            if max_days and written >= max_days:
                break
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--signals", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-days", type=int)
    args = parser.parse_args()
    print(json.dumps({"days": build(args.signals, args.cache, args.output, args.max_days)}))


if __name__ == "__main__":
    main()
