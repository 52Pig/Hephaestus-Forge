"""Combine two frozen KPL strategy sleeves using static capital allocations."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional

import numpy as np

SESSIONS_PER_YEAR = 252


def read_curve(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty daily curve: {path}")
    date_key = "dates" if "dates" in rows[0] else "date"
    dates = [str(row[date_key]) for row in rows]
    returns = np.asarray([float(row["daily_return"]) for row in rows], dtype=np.float64)
    invested = np.asarray([str(row["invested"]).strip().lower() == "true"
                           for row in rows], dtype=bool)
    if (np.any(~np.isfinite(returns)) or any(not date for date in dates)
            or dates != sorted(dates) or len(set(dates)) != len(dates)):
        raise ValueError(f"invalid date or return sequence: {path}")
    if np.any(returns <= -1.0):
        raise ValueError(f"a daily return cannot be <= -100%: {path}")
    return dates, returns, invested


def _trade_boundaries(invested: np.ndarray, cadence: int,
                      first_signal_offset: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Infer each frozen-calendar trade's entry and last active session."""
    active = np.asarray(invested, dtype=bool)
    if cadence < 1 or cadence % 2 == 0:
        raise ValueError("cadence must be a positive odd session count")
    if first_signal_offset < 0:
        raise ValueError("first_signal_offset must be non-negative")
    entries = np.zeros(len(active), dtype=bool)
    exits = np.zeros(len(active), dtype=bool)
    first_entry = first_signal_offset + 1
    for start in range(first_entry, len(active), cadence):
        if not active[start]:
            continue
        end = min(start + cadence - 1, len(active) - 1)
        active_offsets = np.flatnonzero(active[start:end + 1])
        if not len(active_offsets):
            continue
        entries[start] = True
        exits[start + int(active_offsets[-1])] = True
    return entries, exits


def add_execution_costs(returns: np.ndarray, invested: np.ndarray,
                        extra_bps_per_side: float, cadence: int = 9,
                        first_signal_offset: int = 0) -> np.ndarray:
    """Subtract incremental costs at each scheduled trade's entry and exit."""
    values = np.asarray(returns, dtype=np.float64).copy()
    active = np.asarray(invested, dtype=bool)
    if values.ndim != 1 or active.shape != values.shape:
        raise ValueError("returns and invested must be matching one-dimensional arrays")
    if extra_bps_per_side < 0:
        raise ValueError("extra_bps_per_side must be non-negative")
    fee = float(extra_bps_per_side) / 10_000.0
    if not len(values) or fee == 0:
        return values
    entries, exits = _trade_boundaries(active, cadence, first_signal_offset)
    values[entries] -= fee
    values[exits] -= fee
    if np.any(values <= -1.0):
        raise ValueError("execution costs make a daily return <= -100%")
    return values


def combine_sleeves(returns_a: np.ndarray, active_a: np.ndarray,
                    returns_b: np.ndarray, active_b: np.ndarray,
                    weight_a: float) -> tuple[np.ndarray, np.ndarray]:
    """Combine fixed initial capital allocations; unused sleeve cash stays cash."""
    ra = np.asarray(returns_a, dtype=np.float64)
    rb = np.asarray(returns_b, dtype=np.float64)
    aa = np.asarray(active_a, dtype=bool)
    ab = np.asarray(active_b, dtype=bool)
    if not 0.0 < weight_a < 1.0:
        raise ValueError("weight_a must be strictly between 0 and 1")
    if ra.ndim != 1 or rb.shape != ra.shape or aa.shape != ra.shape or ab.shape != ra.shape:
        raise ValueError("both sleeves must have matching one-dimensional curves")
    equity_a = np.cumprod(1.0 + ra)
    equity_b = np.cumprod(1.0 + rb)
    equity = weight_a * equity_a + (1.0 - weight_a) * equity_b
    combined = np.empty_like(equity)
    combined[0] = equity[0] - 1.0
    combined[1:] = equity[1:] / equity[:-1] - 1.0
    weighted_exposure = weight_a * aa.astype(float) + (1.0 - weight_a) * ab.astype(float)
    return combined, weighted_exposure


def summarize(returns: np.ndarray, weighted_exposure: np.ndarray,
              trades_a: int, trades_b: int,
              unique_rebalance_dates: Optional[int] = None) -> dict:
    values = np.asarray(returns, dtype=np.float64)
    exposure = np.asarray(weighted_exposure, dtype=np.float64)
    if values.ndim != 1 or not len(values) or exposure.shape != values.shape:
        raise ValueError("returns and exposure must be matching non-empty arrays")
    equity = np.cumprod(1.0 + values)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    volatility = float(np.std(values, ddof=0))
    return {
        "trades_sleeve_a": int(trades_a),
        "trades_sleeve_b": int(trades_b),
        "sleeve_entries_total": int(trades_a + trades_b),
        "unique_rebalance_dates": (None if unique_rebalance_dates is None
                                   else int(unique_rebalance_dates)),
        "trading_days": int(len(values)),
        "weighted_invested_day_ratio": float(np.mean(exposure)),
        "total_return": float(equity[-1] - 1.0),
        "annualized_return": float(equity[-1] ** (SESSIONS_PER_YEAR / len(values)) - 1.0),
        "max_drawdown": float(np.min(equity / peaks - 1.0)),
        "sharpe": (float(np.mean(values) / volatility * np.sqrt(SESSIONS_PER_YEAR))
                   if volatility else 0.0),
    }


def select_weight(rows: list[dict]) -> dict:
    """Select only from calibration metrics, preferring DD buffer after gates."""
    eligible = [row for row in rows
                if row["calibration"]["annualized_return"] > 0.30
                and row["calibration"]["max_drawdown"] > -0.12
                and row["calibration"]["sharpe"] > 2.0]
    if not eligible:
        eligible = [row for row in rows if row["weight_sleeve_a"] == 0.75]
    return min(eligible, key=lambda row: (
        abs(row["calibration"]["max_drawdown"]),
        -row["calibration"]["sharpe"],
        -row["calibration"]["annualized_return"],
    ))


def _trade_count(active: np.ndarray, cadence: int = 9,
                 first_signal_offset: int = 0) -> int:
    entries, _ = _trade_boundaries(active, cadence, first_signal_offset)
    return int(entries.sum())


def run(calibration_a: Path, calibration_b: Path,
        validation_a: Path, validation_b: Path,
        output_dir: Path, sleeve_a_name: str = "risk_adjusted20",
        sleeve_b_name: str = "api_first", cadence: int = 9) -> dict:
    cal_a_dates, cal_a_returns, cal_a_active = read_curve(calibration_a)
    cal_b_dates, cal_b_returns, cal_b_active = read_curve(calibration_b)
    val_a_dates, val_a_returns, val_a_active = read_curve(validation_a)
    val_b_dates, val_b_returns, val_b_active = read_curve(validation_b)
    if cal_a_dates != cal_b_dates or val_a_dates != val_b_dates:
        raise ValueError("the two sleeves in each period must use the same daily calendar")
    if cadence < 1 or cadence % 2 == 0:
        raise ValueError("cadence must be a positive odd session count")
    cal_trades_a = _trade_count(cal_a_active, cadence)
    cal_trades_b = _trade_count(cal_b_active, cadence)
    val_trades_a = _trade_count(val_a_active, cadence)
    val_trades_b = _trade_count(val_b_active, cadence)
    cal_entries_a, _ = _trade_boundaries(cal_a_active, cadence)
    cal_entries_b, _ = _trade_boundaries(cal_b_active, cadence)
    val_entries_a, _ = _trade_boundaries(val_a_active, cadence)
    val_entries_b, _ = _trade_boundaries(val_b_active, cadence)
    cal_unique_rebalances = int(np.sum(cal_entries_a | cal_entries_b))
    val_unique_rebalances = int(np.sum(val_entries_a | val_entries_b))
    candidate_rows = []
    for weight in (0.25, 0.50, 0.75):
        cal_returns, cal_exposure = combine_sleeves(
            cal_a_returns, cal_a_active, cal_b_returns, cal_b_active, weight)
        val_returns, val_exposure = combine_sleeves(
            val_a_returns, val_a_active, val_b_returns, val_b_active, weight)
        candidate_rows.append({
            "weight_sleeve_a": weight,
            "weight_sleeve_b": 1.0 - weight,
            "calibration": summarize(cal_returns, cal_exposure,
                                     cal_trades_a, cal_trades_b,
                                     cal_unique_rebalances),
            "diagnostic_validation": summarize(val_returns, val_exposure,
                                               val_trades_a, val_trades_b,
                                               val_unique_rebalances),
        })
    selected = select_weight(candidate_rows)
    weight = float(selected["weight_sleeve_a"])

    cost_rows = []
    saved_curves = {}
    for extra_bps in (0.0, 5.0, 10.0):
        cal_a = add_execution_costs(cal_a_returns, cal_a_active, extra_bps, cadence)
        cal_b = add_execution_costs(cal_b_returns, cal_b_active, extra_bps, cadence)
        val_a = add_execution_costs(val_a_returns, val_a_active, extra_bps, cadence)
        val_b = add_execution_costs(val_b_returns, val_b_active, extra_bps, cadence)
        cal, cal_exposure = combine_sleeves(cal_a, cal_a_active, cal_b, cal_b_active, weight)
        val, val_exposure = combine_sleeves(val_a, val_a_active, val_b, val_b_active, weight)
        cost_rows.append({
            "extra_bps_per_side": extra_bps,
            "calibration": summarize(cal, cal_exposure,
                                     cal_trades_a, cal_trades_b,
                                     cal_unique_rebalances),
            "diagnostic_validation": summarize(val, val_exposure,
                                               val_trades_a, val_trades_b,
                                               val_unique_rebalances),
        })
        if extra_bps == 0:
            saved_curves = {
                "calibration": (cal_a_dates, cal, cal_exposure),
                "diagnostic_validation": (val_a_dates, val, val_exposure),
            }

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "blend_weight_grid.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["weight_sleeve_a", "weight_sleeve_b", "calibration_annualized_return",
                  "calibration_max_drawdown", "calibration_sharpe",
                  "validation_annualized_return", "validation_max_drawdown",
                  "validation_sharpe", "calibration_weighted_invested_ratio",
                  "validation_weighted_invested_ratio"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in candidate_rows:
            writer.writerow({
                "weight_sleeve_a": row["weight_sleeve_a"],
                "weight_sleeve_b": row["weight_sleeve_b"],
                "calibration_annualized_return": row["calibration"]["annualized_return"],
                "calibration_max_drawdown": row["calibration"]["max_drawdown"],
                "calibration_sharpe": row["calibration"]["sharpe"],
                "validation_annualized_return": row["diagnostic_validation"]["annualized_return"],
                "validation_max_drawdown": row["diagnostic_validation"]["max_drawdown"],
                "validation_sharpe": row["diagnostic_validation"]["sharpe"],
                "calibration_weighted_invested_ratio": row["calibration"]["weighted_invested_day_ratio"],
                "validation_weighted_invested_ratio": row["diagnostic_validation"]["weighted_invested_day_ratio"],
            })
    for period, (dates, returns, exposure) in saved_curves.items():
        with (output_dir / f"{period}_daily.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["date", "daily_return", "equity",
                                                        "weighted_invested_exposure"])
            writer.writeheader()
            equity = 1.0
            for day, value, exp in zip(dates, returns, exposure):
                equity *= 1.0 + value
                writer.writerow({"date": day, "daily_return": value,
                                 "equity": equity,
                                 "weighted_invested_exposure": exp})

    report = {
        "protocol": {
            "input_curves": {
                "calibration_sleeve_a": str(calibration_a.resolve()),
                "calibration_sleeve_b": str(calibration_b.resolve()),
                "diagnostic_validation_sleeve_a": str(validation_a.resolve()),
                "diagnostic_validation_sleeve_b": str(validation_b.resolve()),
            },
            "sleeves": {"A": sleeve_a_name, "B": sleeve_b_name},
            "calibration_period": [cal_a_dates[0], cal_a_dates[-1]],
            "diagnostic_validation_period": [val_a_dates[0], val_a_dates[-1]],
            "allocation": "fixed initial capital allocation to two independent strategy sleeves; sleeve cash remains cash; no daily rebalancing between sleeves",
            "selection": "weights 25/75, 50/50, 75/25 evaluated on calibration only; require annualized return >30%, MDD >-12%, Sharpe >2, then choose smallest absolute calibration drawdown",
            "rebalance_cadence_odd_sessions": cadence,
            "causality": "the mix weights are frozen for the entire period; both component signals use the existing point-in-time strategy rules; no future daily returns choose weights",
            "cost_stress": "component curves already include stated buy/sell fees; additional 5/10bp per side is charged at each inferred fixed-calendar portfolio trade entry and last active exit day",
            "trade_count_definition": "trades_sleeve_a and trades_sleeve_b count entries separately for each sleeve; sleeve_entries_total is their sum and double-counts same-date sleeve entries; unique_rebalance_dates counts the union of entry dates",
            "validation_status": "diagnostic only: 2026 and prior experiments were inspected, not an untouched holdout",
            "long_history_limit": "actual KPL theme data does not cover 2017-2023; these results do not establish a five-year KPL backtest",
        },
        "selected": selected,
        "weight_grid": candidate_rows,
        "cost_sensitivity": cost_rows,
        "go_live": False,
    }
    (output_dir / "blend_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output_dir / "cost_sensitivity.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["extra_bps_per_side", "calibration_annualized_return",
                  "calibration_max_drawdown", "calibration_sharpe",
                  "validation_annualized_return", "validation_max_drawdown",
                  "validation_sharpe"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in cost_rows:
            writer.writerow({
                "extra_bps_per_side": row["extra_bps_per_side"],
                "calibration_annualized_return": row["calibration"]["annualized_return"],
                "calibration_max_drawdown": row["calibration"]["max_drawdown"],
                "calibration_sharpe": row["calibration"]["sharpe"],
                "validation_annualized_return": row["diagnostic_validation"]["annualized_return"],
                "validation_max_drawdown": row["diagnostic_validation"]["max_drawdown"],
                "validation_sharpe": row["diagnostic_validation"]["sharpe"],
            })
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-a", type=Path, required=True)
    parser.add_argument("--calibration-b", type=Path, required=True)
    parser.add_argument("--validation-a", type=Path, required=True)
    parser.add_argument("--validation-b", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sleeve-a-name", default="risk_adjusted20")
    parser.add_argument("--sleeve-b-name", default="api_first")
    parser.add_argument("--cadence", type=int, default=9)
    args = parser.parse_args()
    report = run(args.calibration_a, args.calibration_b,
                 args.validation_a, args.validation_b,
                 args.output_dir, args.sleeve_a_name, args.sleeve_b_name,
                 args.cadence)
    print(json.dumps({"selected": report["selected"],
                      "cost_sensitivity": report["cost_sensitivity"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
