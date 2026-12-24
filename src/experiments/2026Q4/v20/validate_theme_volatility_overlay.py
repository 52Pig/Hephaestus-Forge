"""Causal volatility-budget and drawdown overlay for frozen KPL portfolio curves.

Exposure for session t uses only realized overlay returns and equity through
t-1. The underlying theme/stock signal and trade path are not changed.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np

SESSIONS_PER_YEAR = 252
BUY_FEE = 0.00031
SELL_FEE = 0.00081


def summarize(returns: Iterable[float], trades: int) -> dict[str, float | int]:
    values = np.asarray(list(returns), dtype=np.float64)
    if values.ndim != 1 or not len(values) or np.any(~np.isfinite(values)):
        raise ValueError("returns must be a non-empty finite one-dimensional series")
    equity = np.cumprod(1.0 + values)
    if np.any(equity <= 0):
        raise ValueError("equity must remain positive")
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    volatility = float(np.std(values, ddof=0))
    years = len(values) / SESSIONS_PER_YEAR
    return {
        "trades": int(trades),
        "trading_days": int(len(values)),
        "total_return": float(equity[-1] - 1.0),
        "annualized_return": float(equity[-1] ** (1.0 / years) - 1.0),
        "max_drawdown": float(np.min(equity / peaks - 1.0)),
        "sharpe": (float(np.mean(values) / volatility * np.sqrt(SESSIONS_PER_YEAR))
                   if volatility else 0.0),
    }


def apply_overlay(base_returns: Iterable[float], invested: Iterable[bool], *,
                  vol_window: int, target_volatility: float,
                  drawdown_trigger: float, drawdown_sensitivity: float,
                  exposure_floor: float, buy_fee: float = BUY_FEE,
                  sell_fee: float = SELL_FEE) -> tuple[np.ndarray, np.ndarray]:
    """Apply a prior-information-only volatility and drawdown exposure cap."""
    base = np.asarray(list(base_returns), dtype=np.float64)
    active = np.asarray(list(invested), dtype=bool)
    if base.ndim != 1 or not len(base) or np.any(~np.isfinite(base)):
        raise ValueError("base_returns must be a non-empty finite series")
    if active.shape != base.shape:
        raise ValueError("invested must match base_returns")
    if vol_window < 3 or vol_window % 2 == 0:
        raise ValueError("vol_window must be an odd integer of at least 3")
    if target_volatility <= 0 or not 0 < drawdown_trigger < 1:
        raise ValueError("target volatility and drawdown trigger must be positive")
    if drawdown_sensitivity < 0 or not 0 < exposure_floor <= 1:
        raise ValueError("invalid sensitivity or exposure floor")
    if buy_fee < 0 or sell_fee < 0:
        raise ValueError("fees must be non-negative")

    adjusted = np.empty_like(base)
    exposures = np.ones_like(base)
    equity = high_watermark = previous_exposure = 1.0
    realized: list[float] = []
    for index, daily_return in enumerate(base):
        prior_drawdown = equity / high_watermark - 1.0
        dd_exposure = max(
            exposure_floor,
            1.0 - drawdown_sensitivity * max(0.0, -prior_drawdown - drawdown_trigger),
        )
        if len(realized) >= vol_window:
            annualized_vol = float(np.std(realized[-vol_window:], ddof=0)
                                   * np.sqrt(SESSIONS_PER_YEAR))
            vol_exposure = (min(1.0, target_volatility / annualized_vol)
                            if annualized_vol > 1e-12 else 1.0)
        else:
            # Do not estimate risk from an incomplete warm-up window.
            vol_exposure = 1.0
        exposure = max(exposure_floor, min(1.0, dd_exposure, vol_exposure))
        resize = exposure - previous_exposure
        resize_cost = 0.0
        if index > 0 and active[index] and active[index - 1]:
            resize_cost = (max(0.0, -resize) * sell_fee
                           + max(0.0, resize) * buy_fee)
        result = exposure * daily_return - resize_cost
        adjusted[index] = result
        exposures[index] = exposure
        realized.append(result)
        equity *= 1.0 + result
        high_watermark = max(high_watermark, equity)
        previous_exposure = exposure
    return adjusted, exposures


def _read_curve(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty daily curve: {path}")
    date_key = "dates" if "dates" in rows[0] else "date"
    dates = [str(row[date_key]) for row in rows]
    returns = np.asarray([float(row["daily_return"]) for row in rows], dtype=np.float64)
    invested = np.asarray([str(row["invested"]).strip().lower() == "true"
                           for row in rows], dtype=bool)
    if (np.any(~np.isfinite(returns)) or any(not day for day in dates)
            or dates != sorted(dates) or len(set(dates)) != len(dates)):
        raise ValueError(f"invalid date or return sequence: {path}")
    return dates, returns, invested


def candidate_grid() -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = [{"name": "no_overlay"}]
    for window in (9, 21, 27, 45):
        for target in (0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60):
            for trigger in (0.03, 0.05, 0.08):
                for sensitivity in (4.0, 8.0, 12.0):
                    for floor in (0.25, 0.50, 0.75):
                        rows.append({
                            "name": (f"vol{target:.2f}_w{window}_dd{trigger:.2f}_"
                                     f"s{sensitivity:.0f}_floor{floor:.2f}"),
                            "vol_window": window,
                            "target_volatility": target,
                            "drawdown_trigger": trigger,
                            "drawdown_sensitivity": sensitivity,
                            "exposure_floor": floor,
                        })
    return rows


def _evaluate(returns: np.ndarray, active: np.ndarray, trades: int,
              candidate: dict) -> tuple[dict, np.ndarray, np.ndarray]:
    if candidate["name"] == "no_overlay":
        adjusted, exposure = returns.copy(), np.ones_like(returns)
    else:
        adjusted, exposure = apply_overlay(
            returns, active,
            vol_window=int(candidate["vol_window"]),
            target_volatility=float(candidate["target_volatility"]),
            drawdown_trigger=float(candidate["drawdown_trigger"]),
            drawdown_sensitivity=float(candidate["drawdown_sensitivity"]),
            exposure_floor=float(candidate["exposure_floor"]),
        )
    return summarize(adjusted, trades), adjusted, exposure


def _calibration_key(row: dict) -> tuple:
    metrics = row["calibration"]
    # First require all stated targets on calibration data, then maximize the
    # drawdown buffer; ties favor Sharpe and annualized return. Validation is
    # deliberately excluded from parameter selection.
    violations = sum((metrics["annualized_return"] <= 0.30,
                      metrics["max_drawdown"] <= -0.12,
                      metrics["sharpe"] <= 1.0))
    distance = (max(0.0, 0.30 - metrics["annualized_return"])
                + max(0.0, abs(metrics["max_drawdown"]) - 0.12)
                + max(0.0, 1.0 - metrics["sharpe"]))
    return (violations, distance, abs(metrics["max_drawdown"]),
            -metrics["sharpe"], -metrics["annualized_return"])


def run(calibration_curve: Path, validation_curve: Path,
        output_dir: Path, calibration_trades: int, validation_trades: int) -> dict:
    dates_cal, base_cal, active_cal = _read_curve(calibration_curve)
    dates_val, base_val, active_val = _read_curve(validation_curve)
    rows = []
    evaluated = {}
    for candidate in candidate_grid():
        cal, cal_returns, cal_exposure = _evaluate(
            base_cal, active_cal, calibration_trades, candidate)
        val, val_returns, val_exposure = _evaluate(
            base_val, active_val, validation_trades, candidate)
        row = {
            "candidate": candidate,
            "calibration": cal,
            "diagnostic_validation": val,
            "calibration_mean_exposure": float(np.mean(cal_exposure)),
            "diagnostic_validation_mean_exposure": float(np.mean(val_exposure)),
        }
        rows.append(row)
        evaluated[str(candidate["name"])] = (cal_returns, cal_exposure,
                                              val_returns, val_exposure)

    selected = min(rows, key=_calibration_key)
    candidate = selected["candidate"]
    cal_returns, cal_exposure, val_returns, val_exposure = evaluated[str(candidate["name"])]
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = ["name", "vol_window", "target_volatility", "drawdown_trigger",
              "drawdown_sensitivity", "exposure_floor", "calibration_annualized_return",
              "calibration_max_drawdown", "calibration_sharpe", "calibration_mean_exposure",
              "diagnostic_validation_annualized_return", "diagnostic_validation_max_drawdown",
              "diagnostic_validation_sharpe", "diagnostic_validation_mean_exposure"]
    with (output_dir / "overlay_grid.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=_calibration_key):
            c = row["candidate"]
            writer.writerow({
                "name": c["name"], "vol_window": c.get("vol_window", ""),
                "target_volatility": c.get("target_volatility", ""),
                "drawdown_trigger": c.get("drawdown_trigger", ""),
                "drawdown_sensitivity": c.get("drawdown_sensitivity", ""),
                "exposure_floor": c.get("exposure_floor", ""),
                "calibration_annualized_return": row["calibration"]["annualized_return"],
                "calibration_max_drawdown": row["calibration"]["max_drawdown"],
                "calibration_sharpe": row["calibration"]["sharpe"],
                "calibration_mean_exposure": row["calibration_mean_exposure"],
                "diagnostic_validation_annualized_return": row["diagnostic_validation"]["annualized_return"],
                "diagnostic_validation_max_drawdown": row["diagnostic_validation"]["max_drawdown"],
                "diagnostic_validation_sharpe": row["diagnostic_validation"]["sharpe"],
                "diagnostic_validation_mean_exposure": row["diagnostic_validation_mean_exposure"],
            })

    for filename, dates, base, adjusted, exposure in (
        ("calibration_daily.csv", dates_cal, base_cal, cal_returns, cal_exposure),
        ("diagnostic_validation_daily.csv", dates_val, base_val, val_returns, val_exposure),
    ):
        with (output_dir / filename).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["date", "base_return", "exposure",
                                                        "overlay_return", "equity"])
            writer.writeheader()
            equity = 1.0
            for day, base_return, exp, result in zip(dates, base, exposure, adjusted):
                equity *= 1.0 + result
                writer.writerow({"date": day, "base_return": base_return,
                                 "exposure": exp, "overlay_return": result,
                                 "equity": equity})

    report = {
        "protocol": {
            "base_strategy": "9-session theme sustainability Top-1; risk_adjusted20; 5-stock equal weight; 1% single-stock stop",
            "calibration_period": [dates_cal[0], dates_cal[-1]],
            "diagnostic_validation_period": [dates_val[0], dates_val[-1]],
            "selection": "calibration metrics only; minimize drawdown after satisfying annualized return >30%, max drawdown <12%, Sharpe >1",
            "causality": "session t exposure uses only overlay equity, high watermark, and realized returns through t-1; no future signal or price enters sizing",
            "overlay": "exposure is the lower of a prior-drawdown cap and a trailing realized-volatility target cap; no leverage; incremental resize fee is approximated only across consecutive invested sessions",
            "base_costs": "underlying daily returns already include modeled buy/sell fees and daily-stop assumptions; impact, queue priority, suspensions, and limit-lock execution remain unmodeled",
            "validation_status": "diagnostic only; both years and prior overlay experiments were previously inspected, so 2026 is not an untouched holdout",
            "long_history_limit": "the real KPL theme/member data used by this strategy does not support a 2017-2023 KPL out-of-sample test",
        },
        "selected": selected,
        "baseline_calibration": rows[0]["calibration"],
        "baseline_diagnostic_validation": rows[0]["diagnostic_validation"],
        "candidate_count": len(rows),
        "go_live": False,
        "candidates": rows,
    }
    (output_dir / "overlay_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-curve", type=Path, required=True)
    parser.add_argument("--validation-curve", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calibration-trades", type=int, required=True)
    parser.add_argument("--validation-trades", type=int, required=True)
    args = parser.parse_args()
    report = run(args.calibration_curve, args.validation_curve, args.output_dir,
                 args.calibration_trades, args.validation_trades)
    print(json.dumps({"selected": report["selected"],
                      "baseline_calibration": report["baseline_calibration"],
                      "baseline_diagnostic_validation": report["baseline_diagnostic_validation"],
                      "candidate_count": report["candidate_count"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
