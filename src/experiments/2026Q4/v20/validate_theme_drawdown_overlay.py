"""Research a causal drawdown exposure overlay on frozen theme-strategy curves.

Overlay exposure for session t is computed only from equity/high-watermark
through t-1. This is a diagnostic approximation: daily base returns are scaled
and incremental overlay resize costs are charged separately.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np


BUY_FEE = 0.00031
SELL_FEE = 0.00081
SESSIONS_PER_YEAR = 252


def summarize(returns: Iterable[float], trades: int) -> dict[str, float | int]:
    values = np.asarray(list(returns), dtype=np.float64)
    if values.ndim != 1 or not len(values) or np.any(~np.isfinite(values)):
        raise ValueError("returns must be a non-empty finite one-dimensional series")
    equity = np.cumprod(1.0 + values)
    if np.any(equity <= 0):
        raise ValueError("equity must remain positive")
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    volatility = float(np.std(values, ddof=0))
    sharpe = float(np.mean(values) / volatility * np.sqrt(SESSIONS_PER_YEAR)) if volatility else 0.0
    years = len(values) / SESSIONS_PER_YEAR
    return {
        "trades": int(trades),
        "trading_days": int(len(values)),
        "total_return": float(equity[-1] - 1.0),
        "annualized_return": float(equity[-1] ** (1.0 / years) - 1.0),
        "max_drawdown": float(np.min(equity / peaks - 1.0)),
        "sharpe": sharpe,
    }


def exposure_from_prior_drawdown(drawdown: float, trigger: float,
                                 sensitivity: float, floor: float) -> float:
    if not 0 < trigger < 1 or sensitivity < 0 or not 0 <= floor <= 1:
        raise ValueError("invalid overlay parameters")
    depth = max(0.0, -float(drawdown) - trigger)
    return max(floor, 1.0 - sensitivity * depth)


def apply_overlay(base_returns: Iterable[float], trigger: float,
                  sensitivity: float, floor: float,
                  buy_fee: float = BUY_FEE,
                  sell_fee: float = SELL_FEE,
                  invested: Iterable[bool] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Scale each day's return by exposure chosen at the previous close.

    The separate resize charge applies only to changes in overlay exposure;
    baseline transaction costs are already embedded in base_returns. A resize
    fee is charged only when the base strategy is invested on consecutive days.
    """
    base = np.asarray(list(base_returns), dtype=np.float64)
    if base.ndim != 1 or not len(base) or np.any(~np.isfinite(base)):
        raise ValueError("base_returns must be a non-empty finite series")
    if buy_fee < 0 or sell_fee < 0:
        raise ValueError("fees must be non-negative")
    active = (np.ones(len(base), dtype=bool) if invested is None
              else np.asarray(list(invested), dtype=bool))
    if active.shape != base.shape:
        raise ValueError("invested must match base_returns")

    adjusted = np.empty_like(base)
    exposures = np.empty_like(base)
    equity = high_watermark = 1.0
    previous_exposure = 1.0
    for index, daily_return in enumerate(base):
        prior_drawdown = equity / high_watermark - 1.0
        exposure = exposure_from_prior_drawdown(
            prior_drawdown, trigger, sensitivity, floor)
        resize = exposure - previous_exposure
        already_holding = index > 0 and active[index] and active[index - 1]
        resize_cost = ((max(0.0, -resize) * sell_fee
                        + max(0.0, resize) * buy_fee)
                       if already_holding else 0.0)
        adjusted_return = exposure * daily_return - resize_cost
        adjusted[index] = adjusted_return
        exposures[index] = exposure
        equity *= 1.0 + adjusted_return
        high_watermark = max(high_watermark, equity)
        previous_exposure = exposure
    return adjusted, exposures


def _read_curve(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty or malformed daily curve: {path}")
    date_column = "dates" if "dates" in rows[0] else "date"
    dates = [row[date_column] for row in rows]
    returns = np.asarray([float(row["daily_return"]) for row in rows], dtype=np.float64)
    invested = np.asarray([row["invested"].strip().lower() == "true"
                           for row in rows], dtype=bool)
    if not rows or any(not date for date in dates):
        raise ValueError(f"empty or malformed daily curve: {path}")
    return dates, returns, invested


def target_checks(metrics: dict[str, float | int]) -> dict[str, bool]:
    return {
        "annualized_return_gt_30pct": float(metrics["annualized_return"]) > 0.30,
        "max_drawdown_lt_12pct": float(metrics["max_drawdown"]) > -0.12,
        "sharpe_gt_1": float(metrics["sharpe"]) > 1.0,
    }


def candidate_grid() -> list[dict[str, float | str]]:
    candidates: list[dict[str, float | str]] = [{"name": "no_overlay"}]
    for trigger in (0.03, 0.05, 0.08):
        for sensitivity in (4.0, 8.0, 12.0):
            for floor in (0.25, 0.50):
                candidates.append({
                    "name": f"dd{trigger:.2f}_s{sensitivity:.0f}_floor{floor:.2f}",
                    "trigger": trigger,
                    "sensitivity": sensitivity,
                    "floor": floor,
                })
    return candidates


def evaluate_candidate(base_returns: np.ndarray, trades: int,
                       candidate: dict[str, float | str],
                       invested: np.ndarray | None = None) -> tuple[dict, np.ndarray, np.ndarray]:
    if candidate["name"] == "no_overlay":
        adjusted = base_returns.copy()
        exposure = np.ones_like(adjusted)
    else:
        adjusted, exposure = apply_overlay(
            base_returns, float(candidate["trigger"]),
            float(candidate["sensitivity"]), float(candidate["floor"]),
            invested=invested)
    return summarize(adjusted, trades), adjusted, exposure


def _selection_key(row: dict) -> tuple:
    metrics = row["calibration"]
    checks = target_checks(metrics)
    distance = (
        max(0.0, 0.30 - float(metrics["annualized_return"]))
        + max(0.0, abs(float(metrics["max_drawdown"])) - 0.12)
        + max(0.0, 1.0 - float(metrics["sharpe"]))
    )
    # Among target-passing candidates, prefer lower drawdown, then higher
    # Sharpe and return; never optimize 2026 outcomes here.
    return (
        sum(not value for value in checks.values()), distance,
        abs(float(metrics["max_drawdown"])),
        -float(metrics["sharpe"]), -float(metrics["annualized_return"]),
    )


def run(calibration_curve: Path, validation_curve: Path,
        calibration_trades: int, validation_trades: int,
        output_dir: Path) -> dict:
    dates_cal, base_cal, active_cal = _read_curve(calibration_curve)
    dates_val, base_val, active_val = _read_curve(validation_curve)
    rows = []
    for candidate in candidate_grid():
        cal_metrics, cal_returns, cal_exposure = evaluate_candidate(
            base_cal, calibration_trades, candidate, active_cal)
        val_metrics, val_returns, val_exposure = evaluate_candidate(
            base_val, validation_trades, candidate, active_val)
        rows.append({
            "candidate": candidate,
            "calibration": cal_metrics,
            "calibration_target_checks": target_checks(cal_metrics),
            "diagnostic_validation": val_metrics,
            "diagnostic_validation_target_checks": target_checks(val_metrics),
            "calibration_mean_exposure": float(np.mean(cal_exposure)),
            "validation_mean_exposure": float(np.mean(val_exposure)),
            "calibration_exposure_changes": int(np.sum(np.abs(np.diff(cal_exposure)) > 1e-12)),
            "validation_exposure_changes": int(np.sum(np.abs(np.diff(val_exposure)) > 1e-12)),
        })
    selected = min(rows, key=_selection_key)
    chosen = selected["candidate"]
    final_cal, cal_returns, cal_exposure = evaluate_candidate(
        base_cal, calibration_trades, chosen, active_cal)
    final_val, val_returns, val_exposure = evaluate_candidate(
        base_val, validation_trades, chosen, active_val)

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "overlay_grid.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["name", "trigger", "sensitivity", "floor", "calibration_trades",
                  "calibration_total_return", "calibration_annualized_return",
                  "calibration_max_drawdown", "calibration_sharpe",
                  "calibration_mean_exposure", "validation_trades",
                  "validation_total_return", "validation_annualized_return",
                  "validation_max_drawdown", "validation_sharpe",
                  "validation_mean_exposure", "calibration_pass", "validation_pass"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=_selection_key):
            c, v, p = row["candidate"], row["calibration"], row["diagnostic_validation"]
            writer.writerow({
                "name": c["name"], "trigger": c.get("trigger", ""),
                "sensitivity": c.get("sensitivity", ""), "floor": c.get("floor", ""),
                "calibration_trades": v["trades"],
                "calibration_total_return": v["total_return"],
                "calibration_annualized_return": v["annualized_return"],
                "calibration_max_drawdown": v["max_drawdown"],
                "calibration_sharpe": v["sharpe"],
                "calibration_mean_exposure": row["calibration_mean_exposure"],
                "validation_trades": p["trades"],
                "validation_total_return": p["total_return"],
                "validation_annualized_return": p["annualized_return"],
                "validation_max_drawdown": p["max_drawdown"],
                "validation_sharpe": p["sharpe"],
                "validation_mean_exposure": row["validation_mean_exposure"],
                "calibration_pass": all(row["calibration_target_checks"].values()),
                "validation_pass": all(row["diagnostic_validation_target_checks"].values()),
            })

    for filename, dates, base, adjusted, exposure in (
        ("calibration_daily.csv", dates_cal, base_cal, cal_returns, cal_exposure),
        ("validation_daily.csv", dates_val, base_val, val_returns, val_exposure),
    ):
        with (output_dir / filename).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["date", "base_return", "exposure",
                                                        "overlay_return", "equity"])
            writer.writeheader()
            equity = 1.0
            for date, base_return, exp, result in zip(dates, base, exposure, adjusted):
                equity *= 1.0 + result
                writer.writerow({"date": date, "base_return": base_return,
                                 "exposure": exp, "overlay_return": result,
                                 "equity": equity})

    report = {
        "protocol": {
            "base_strategy": "9-session theme survival Top-1; risk_adjusted20 stock ranking; 5-stock equal-weight basket; 1% stop",
            "calibration_period": [dates_cal[0], dates_cal[-1]],
            "diagnostic_validation_period": [dates_val[0], dates_val[-1]],
            "overlay_state": "exposure for day t uses only equity/high-watermark through day t-1",
            "overlay_execution": "scale base daily net return; charge incremental resizing at 0.031% buy / 0.081% sell only across consecutive invested sessions",
            "caveat": "validation years and grid have been inspected in prior work; this is diagnostic, not an untouched holdout",
            "selection": "calibrate only on 2025: minimize target violations/distance, then prefer lower drawdown, higher Sharpe, return",
            "target": {"annualized_return_gt": 0.30, "max_drawdown_gt": -0.12, "sharpe_gt": 1.0},
        },
        "selected": {
            "candidate": chosen,
            "calibration": final_cal,
            "calibration_target_checks": target_checks(final_cal),
            "diagnostic_validation": final_val,
            "diagnostic_validation_target_checks": target_checks(final_val),
        },
        "grid_count": len(rows),
        "calibration_candidates": rows,
        "go_live": False,
    }
    (output_dir / "overlay_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-curve", type=Path, required=True)
    parser.add_argument("--validation-curve", type=Path, required=True)
    parser.add_argument("--calibration-trades", type=int, required=True)
    parser.add_argument("--validation-trades", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.calibration_curve, args.validation_curve,
                 args.calibration_trades, args.validation_trades,
                 args.output_dir)
    print(json.dumps(report["selected"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
