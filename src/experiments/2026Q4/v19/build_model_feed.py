"""Generate a serialized model-score day feed for the V19 backtester."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from execution_simulator import Bar
from streaming_mlp import NumericMLP, date_arrays


def canonical_code(code: str) -> str:
    return code.upper().split(".")[0].zfill(6)


def build(checkpoint: Path, feature_cache: Path, execution_cache: Path,
          output: Path, max_dates: int | None = None, batch_size: int = 256) -> None:
    ckpt = torch.load(checkpoint, map_location="cpu")
    model = NumericMLP(int(ckpt["input_dim"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    feature_right = feature_cache / "right"
    dates = sorted(p.name.split("_", 1)[0] for p in feature_right.glob("*_log_return.npy"))
    execution_dates = set(json.loads((execution_cache / "dates.json").read_text(encoding="utf-8")))
    signal_days = []
    with torch.inference_mode():
        for date in dates:
            if date not in execution_dates:
                continue
            codes = json.loads((feature_right / f"{date}_codes.json").read_text(encoding="utf-8"))
            x, _ = date_arrays(feature_right, date)
            predictions = []
            for start in range(0, len(x), batch_size):
                predictions.extend(model(torch.from_numpy(x[start:start + batch_size])).numpy().tolist())
            execution_codes = json.loads((execution_cache / f"{date}_codes.json").read_text(encoding="utf-8"))
            positions = {canonical_code(code): i for i, code in enumerate(execution_codes)}
            joined_codes, scores = [], []
            for i, code in enumerate(codes):
                if canonical_code(code) not in positions or not np.isfinite(predictions[i]):
                    continue
                joined_codes.append(code)
                scores.append(float(predictions[i]))
            signal_days.append({"date": date, "codes": joined_codes, "scores": scores})
    execution_dates = sorted(d for d in execution_dates if d in set(signal["date"] for signal in signal_days))
    signal_by_date = {day["date"]: day for day in signal_days}
    days = []
    all_execution_dates = sorted(json.loads((execution_cache / "dates.json").read_text(encoding="utf-8")))
    execution_next = {left: right for left, right in zip(all_execution_dates, all_execution_dates[1:])}
    for signal_date, signal in signal_by_date.items():
        trade_date = execution_next.get(signal_date)
        if trade_date is None:
            continue
        execution_codes = json.loads((execution_cache / f"{trade_date}_codes.json").read_text(encoding="utf-8"))
        positions = {canonical_code(code): i for i, code in enumerate(execution_codes)}
        signal_codes = json.loads((execution_cache / f"{signal_date}_codes.json").read_text(encoding="utf-8"))
        signal_positions = {canonical_code(code): i for i, code in enumerate(signal_codes)}
        signal_closes = np.load(execution_cache / "close" / f"{signal_date}.npy", mmap_mode="r")
        arrays = {field: np.load(execution_cache / field / f"{trade_date}.npy", mmap_mode="r")
                  for field in ("open", "close", "high", "low", "amount", "open_volume", "limit_up", "limit_down")}
        bars, joined_codes, joined_scores = {}, [], []
        for code, score in zip(signal["codes"], signal["scores"]):
            j = positions.get(canonical_code(code))
            signal_index = signal_positions.get(canonical_code(code))
            if signal_index is None:
                continue
            joined_codes.append(code)
            joined_scores.append(score)
            reference_price = float(signal_closes[signal_index])
            if j is None:
                bars[code] = {"open": reference_price, "close": reference_price,
                              "high": reference_price, "low": reference_price,
                              "volume": 0, "amount": 0.0, "suspended": True,
                              "reference_price": reference_price}
                continue
            open_price, close_price = float(arrays["open"][j]), float(arrays["close"][j])
            limit_up, limit_down = float(arrays["limit_up"][j]), float(arrays["limit_down"][j])
            bars[code] = {"open": open_price, "close": close_price,
                          "high": float(arrays["high"][j]), "low": float(arrays["low"][j]),
                          "volume": int(arrays["open_volume"][j]), "amount": float(arrays["amount"][j]),
                          "limit_up": limit_up or None, "limit_down": limit_down or None,
                          "buy_queue_empty": bool(limit_down and open_price <= limit_down),
                          "sell_queue_empty": bool(limit_up and open_price >= limit_up),
                          "reference_price": reference_price}
        days.append({"date": trade_date, "signal_date": signal_date,
                     "codes": joined_codes, "scores": joined_scores, "bars": bars})
        if max_dates and len(days) >= max_dates:
            break
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(days), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--feature-cache", required=True, type=Path)
    parser.add_argument("--execution-cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-dates", type=int)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    build(args.checkpoint, args.feature_cache, args.execution_cache, args.output, args.max_dates, args.batch_size)
