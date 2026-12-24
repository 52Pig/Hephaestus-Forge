"""Apply a causal portfolio drawdown throttle to an existing daily curve."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def apply_overlay(frame: pd.DataFrame, trigger: float, recovery: float,
                  reduced_exposure: float) -> tuple[pd.DataFrame, dict]:
    if "date" not in frame.columns and "dates" in frame.columns:
        frame = frame.rename(columns={"dates": "date"})
    required = {"date", "daily_return", "equity", "invested"}
    if not required.issubset(frame.columns):
        raise ValueError(f"daily curve missing columns: {required - set(frame.columns)}")
    if not (0.0 < trigger < 1.0 and 0.0 <= recovery < trigger and
            0.0 <= reduced_exposure <= 1.0):
        raise ValueError("require 0 <= recovery < trigger < 1 and exposure in [0, 1]")
    returns = pd.to_numeric(frame.daily_return, errors="coerce").to_numpy(float)
    if not np.isfinite(returns).all():
        raise ValueError("daily_return contains non-finite values")
    base_equity = np.cumprod(1.0 + returns)
    peak = 1.0
    exposure = np.ones(len(returns), dtype=float)
    throttled = False
    for i, value in enumerate(base_equity):
        peak = max(peak, value)
        drawdown = value / peak - 1.0
        if not throttled and drawdown <= -trigger:
            throttled = True
        elif throttled and drawdown >= -recovery:
            throttled = False
        exposure[i] = reduced_exposure if throttled else 1.0
    adjusted_returns = returns * exposure
    adjusted_equity = np.cumprod(1.0 + adjusted_returns)
    adjusted_peak = np.maximum.accumulate(np.r_[1.0, adjusted_equity])[1:]
    drawdown = adjusted_equity / adjusted_peak - 1.0
    active = frame.invested.astype(bool).to_numpy() & (exposure > 0)
    volatility = float(np.std(adjusted_returns))
    years = max(len(adjusted_returns) / 252.0, 1.0 / 252.0)
    result = {
        "trading_days": int(len(adjusted_returns)),
        "active_trade_days": int(active.sum()),
        "invested_day_ratio": float(active.mean()),
        "total_return": float(adjusted_equity[-1] - 1.0),
        "annualized_return": float(adjusted_equity[-1] ** (1.0 / years) - 1.0),
        "max_drawdown": float(drawdown.min()),
        "sharpe": float(np.mean(adjusted_returns) / volatility * np.sqrt(252.0))
        if volatility > 0 else 0.0,
        "throttle_days": int(np.sum(exposure < 1.0)),
        "trigger": trigger, "recovery": recovery,
        "reduced_exposure": reduced_exposure,
    }
    output = frame.copy()
    output["overlay_exposure"] = exposure
    output["overlay_daily_return"] = adjusted_returns
    output["overlay_equity"] = adjusted_equity
    output["overlay_drawdown"] = drawdown
    return output, result


def main(args):
    frame = pd.read_csv(args.input, dtype={"date": str})
    output, summary = apply_overlay(frame, args.trigger, args.recovery,
                                    args.reduced_exposure)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False, encoding="utf-8-sig")
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps({"input": str(args.input.resolve()),
                                        "summary": summary},
                                       ensure_ascii=False, indent=2),
                            encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--trigger", type=float, required=True)
    parser.add_argument("--recovery", type=float, required=True)
    parser.add_argument("--reduced-exposure", type=float, required=True)
    main(parser.parse_args())
