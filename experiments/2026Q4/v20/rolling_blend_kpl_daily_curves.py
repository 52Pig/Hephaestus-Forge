"""Walk-forward allocation between two independent KPL strategy sleeves."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from blend_kpl_daily_curves import (
    add_execution_costs,
    combine_sleeves,
    read_curve,
    summarize,
    _trade_boundaries,
    _trade_count,
)

WEIGHTS = (0.25, 0.50, 0.75)


def _apply_targets(returns_a: np.ndarray, returns_b: np.ndarray,
                   active_a: np.ndarray, active_b: np.ndarray,
                   target_changes: dict[int, float],
                   initial_weight: float = 0.50,
                   capital_resets: Optional[dict[int, float]] = None
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply target allocations only at decision dates; sleeve weights drift between them."""
    ra = np.asarray(returns_a, dtype=np.float64)
    rb = np.asarray(returns_b, dtype=np.float64)
    aa = np.asarray(active_a, dtype=bool)
    ab = np.asarray(active_b, dtype=bool)
    if (ra.ndim != 1 or rb.shape != ra.shape or aa.shape != ra.shape
            or ab.shape != ra.shape):
        raise ValueError("sleeve returns and active flags must be matching 1D arrays")
    if not 0.0 < initial_weight < 1.0:
        raise ValueError("initial_weight must be strictly between 0 and 1")
    if any(index < 0 or index >= len(ra) for index in target_changes):
        raise ValueError("a target date is outside the return series")
    if any(not 0.0 < weight < 1.0 for weight in target_changes.values()):
        raise ValueError("all target weights must be strictly between 0 and 1")
    resets = capital_resets or {}
    if any(index < 0 or index >= len(ra) for index in resets):
        raise ValueError("a capital reset date is outside the return series")
    if any(not 0.0 < weight < 1.0 for weight in resets.values()):
        raise ValueError("capital reset weights must be strictly between 0 and 1")

    value_a = initial_weight
    value_b = 1.0 - initial_weight
    daily = np.zeros(len(ra), dtype=np.float64)
    exposure = np.zeros(len(ra), dtype=np.float64)
    target_path = np.full(len(ra), initial_weight, dtype=np.float64)
    realized_weight = np.zeros(len(ra), dtype=np.float64)
    current_target = initial_weight
    for index in range(len(ra)):
        if index in resets:
            current_target = float(resets[index])
            value_a = current_target
            value_b = 1.0 - current_target
            target_path[index] = current_target
            total_previous = 1.0
        else:
            total_previous = value_a + value_b
        if index in target_changes:
            current_target = float(target_changes[index])
            total = total_previous
            value_a = total * current_target
            value_b = total * (1.0 - current_target)
        total_before = value_a + value_b
        realized_weight[index] = value_a / total_before
        target_path[index] = current_target
        exposure[index] = (realized_weight[index] * aa[index]
                           + (1.0 - realized_weight[index]) * ab[index])
        value_a *= 1.0 + ra[index]
        value_b *= 1.0 + rb[index]
        total_after = value_a + value_b
        if not np.isfinite(total_after) or total_after <= 0.0:
            raise ValueError("combined sleeve equity must remain finite and positive")
        daily[index] = total_after / total_previous - 1.0
    return daily, exposure, target_path, realized_weight


def select_past_weight(returns_a: np.ndarray, returns_b: np.ndarray,
                       active_a: np.ndarray, active_b: np.ndarray,
                       min_history: int = 63,
                       target_rebalance_offsets: Iterable[int] = (),
                       candidates: Iterable[float] = WEIGHTS
                       ) -> tuple[float, dict]:
    """Choose a weight using only the supplied completed historical window."""
    ra = np.asarray(returns_a, dtype=np.float64)
    rb = np.asarray(returns_b, dtype=np.float64)
    aa = np.asarray(active_a, dtype=bool)
    ab = np.asarray(active_b, dtype=bool)
    if ra.ndim != 1 or rb.shape != ra.shape or aa.shape != ra.shape or ab.shape != ra.shape:
        raise ValueError("historical sleeve arrays must have matching 1D shapes")
    if min_history < 1:
        raise ValueError("min_history must be positive")
    weights = tuple(float(weight) for weight in candidates)
    if not weights or any(not 0.0 < weight < 1.0 for weight in weights):
        raise ValueError("candidate weights must be non-empty and strictly between 0 and 1")
    if len(ra) < min_history:
        return 0.50, {"warmup": True, "history_days": int(len(ra)), "candidates": []}

    rebalance_offsets = tuple(int(index) for index in target_rebalance_offsets)
    if any(index < 0 or index >= len(ra) for index in rebalance_offsets):
        raise ValueError("a historical rebalance offset is outside the lookback")
    rows = []
    for weight in weights:
        changes = {index: weight for index in rebalance_offsets}
        daily, exposure, _, _ = _apply_targets(
            ra, rb, aa, ab, changes, initial_weight=weight)
        metrics = summarize(daily, exposure, 0, 0)
        row = {"weight_sleeve_a": weight, **metrics}
        rows.append(row)
    eligible = [row for row in rows
                if row["annualized_return"] > 0.0
                and row["max_drawdown"] > -0.12
                and row["sharpe"] > 0.0]
    if not eligible:
        return 0.50, {"warmup": False, "history_days": int(len(ra)),
                      "fallback": True, "candidates": rows}
    selected = max(eligible, key=lambda row: (
        row["sharpe"], row["max_drawdown"], row["annualized_return"]))
    return float(selected["weight_sleeve_a"]), {
        "warmup": False,
        "history_days": int(len(ra)),
        "fallback": False,
        "selected_trailing_metrics": selected,
        "candidates": rows,
    }


def simulate_walk_forward(returns_a: np.ndarray, returns_b: np.ndarray,
                          active_a: np.ndarray, active_b: np.ndarray,
                          segment_starts: list[int], cadence: int = 9,
                          lookback: int = 63, initial_weight: float = 0.50,
                          capital_reset_indices: Iterable[int] = ()
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                     np.ndarray, list[dict]]:
    """Update sleeve targets at odd-cadence entries using prior completed returns."""
    if cadence < 1 or cadence % 2 == 0:
        raise ValueError("cadence must be a positive odd session count")
    if lookback < 1:
        raise ValueError("lookback must be positive")
    ra = np.asarray(returns_a, dtype=np.float64)
    rb = np.asarray(returns_b, dtype=np.float64)
    aa = np.asarray(active_a, dtype=bool)
    ab = np.asarray(active_b, dtype=bool)
    if ra.ndim != 1 or rb.shape != ra.shape or aa.shape != ra.shape or ab.shape != ra.shape:
        raise ValueError("sleeve arrays must have matching 1D shapes")
    if any(start < 0 or start >= len(ra) for start in segment_starts):
        raise ValueError("segment starts must fall inside the return series")

    schedule = []
    for segment_number, segment_start in enumerate(segment_starts):
        segment_end = (segment_starts[segment_number + 1]
                       if segment_number + 1 < len(segment_starts) else len(ra))
        if segment_end <= segment_start:
            raise ValueError("segment starts must be strictly increasing")
        schedule.extend(range(segment_start + 1, segment_end, cadence))

    changes = {}
    decisions = []
    for index in schedule:
            history_start = max(0, index - lookback)
            history_rebalances = [point - history_start for point in schedule
                                  if history_start <= point < index]
            selected, diagnostics = select_past_weight(
                ra[history_start:index], rb[history_start:index],
                aa[history_start:index], ab[history_start:index],
                min_history=lookback,
                target_rebalance_offsets=history_rebalances,
            )
            changes[index] = selected
            decisions.append({
                "index": index,
                "history_start_index": history_start,
                "history_end_index_exclusive": index,
                "history_days": diagnostics["history_days"],
                "warmup": diagnostics.get("warmup", False),
                "fallback": diagnostics.get("fallback", False),
                "selected_weight_sleeve_a": selected,
                "candidate_metrics": diagnostics.get("candidates", []),
            })
    reset_map = {int(index): initial_weight for index in capital_reset_indices}
    daily, exposure, targets, realized = _apply_targets(
        ra, rb, aa, ab, changes, initial_weight, reset_map)
    return daily, exposure, targets, realized, decisions


def run(calibration_a: Path, calibration_b: Path,
        validation_a: Path, validation_b: Path, output_dir: Path,
        cadence: int = 9, lookback: int = 63) -> dict:
    cal_dates_a, cal_ra, cal_aa = read_curve(calibration_a)
    cal_dates_b, cal_rb, cal_ab = read_curve(calibration_b)
    val_dates_a, val_ra, val_aa = read_curve(validation_a)
    val_dates_b, val_rb, val_ab = read_curve(validation_b)
    if cal_dates_a != cal_dates_b or val_dates_a != val_dates_b:
        raise ValueError("each pair of sleeves must use the same daily calendar")
    if set(cal_dates_a).intersection(val_dates_a):
        raise ValueError("calibration and validation dates must not overlap")
    if cadence < 1 or cadence % 2 == 0:
        raise ValueError("cadence must be a positive odd session count")
    if lookback < 1:
        raise ValueError("lookback must be positive")

    all_dates = cal_dates_a + val_dates_a
    if all_dates != sorted(all_dates) or len(set(all_dates)) != len(all_dates):
        raise ValueError("calibration and validation calendars must be strictly chronological")
    n_cal = len(cal_dates_a)
    segments = [(0, n_cal), (n_cal, len(all_dates))]
    output_dir.mkdir(parents=True, exist_ok=True)

    cost_results = []
    decision_exports = []
    for extra_bps in (0.0, 5.0, 10.0):
        cal_a = add_execution_costs(cal_ra, cal_aa, extra_bps, cadence)
        cal_b = add_execution_costs(cal_rb, cal_ab, extra_bps, cadence)
        val_a = add_execution_costs(val_ra, val_aa, extra_bps, cadence)
        val_b = add_execution_costs(val_rb, val_ab, extra_bps, cadence)
        ra = np.r_[cal_a, val_a]
        rb = np.r_[cal_b, val_b]
        active_a = np.r_[cal_aa, val_aa]
        active_b = np.r_[cal_ab, val_ab]
        dynamic, exposure, target_path, realized_path, decisions = simulate_walk_forward(
            ra, rb, active_a, active_b,
            [0, n_cal], cadence=cadence, lookback=lookback,
            capital_reset_indices=[n_cal],
        )
        decision_exports.extend({
            "extra_bps_per_side": extra_bps,
            "date": all_dates[row["index"]],
            "lookback_start": all_dates[row["history_start_index"]],
            "lookback_end": all_dates[row["history_end_index_exclusive"] - 1],
            "history_days": row["history_days"],
            "warmup": row["warmup"],
            "fallback": row["fallback"],
            "selected_weight_sleeve_a": row["selected_weight_sleeve_a"],
            "candidate_metrics": row["candidate_metrics"],
        } for row in decisions)

        period_rows = {}
        for period, start, end, dates, source_a, source_b in (
            ("calibration", 0, n_cal, cal_dates_a, cal_aa, cal_ab),
            ("diagnostic_validation", n_cal, len(all_dates), val_dates_a, val_aa, val_ab),
        ):
            a_entries, _ = _trade_boundaries(source_a, cadence)
            b_entries, _ = _trade_boundaries(source_b, cadence)
            unique_entries = int(np.sum(a_entries | b_entries))
            period_rows[period] = summarize(
                dynamic[start:end], exposure[start:end],
                _trade_count(source_a, cadence), _trade_count(source_b, cadence),
                unique_entries,
            )
            static_a, static_exposure = combine_sleeves(
                (cal_a if period == "calibration" else val_a), source_a,
                (cal_b if period == "calibration" else val_b), source_b, 0.75,
            )
            period_rows[period]["static_75_25"] = summarize(
                static_a, static_exposure,
                _trade_count(source_a, cadence), _trade_count(source_b, cadence),
                unique_entries,
            )

            equity = np.cumprod(1.0 + dynamic[start:end])
            with (output_dir / f"{period}_dynamic_{int(extra_bps)}bp.csv").open(
                    "w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "date", "daily_return", "equity", "weighted_invested_exposure",
                    "target_weight_sleeve_a", "realized_weight_sleeve_a",
                ])
                writer.writeheader()
                for i, date in enumerate(dates, start=start):
                    writer.writerow({
                        "date": date,
                        "daily_return": dynamic[i],
                        "equity": equity[i - start],
                        "weighted_invested_exposure": exposure[i],
                        "target_weight_sleeve_a": target_path[i],
                        "realized_weight_sleeve_a": realized_path[i],
                    })
        cost_results.append({"extra_bps_per_side": extra_bps, **period_rows})

    with (output_dir / "rolling_allocation_decisions.csv").open(
            "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "extra_bps_per_side", "date", "lookback_start", "lookback_end",
            "history_days", "warmup", "fallback", "selected_weight_sleeve_a",
            "candidate_metrics",
        ])
        writer.writeheader()
        for row in decision_exports:
            writer.writerow({**row,
                             "candidate_metrics": json.dumps(
                                 row["candidate_metrics"], ensure_ascii=False)})

    report = {
        "protocol": {
            "input_curves": {
                "calibration_sleeve_a": str(calibration_a.resolve()),
                "calibration_sleeve_b": str(calibration_b.resolve()),
                "diagnostic_validation_sleeve_a": str(validation_a.resolve()),
                "diagnostic_validation_sleeve_b": str(validation_b.resolve()),
            },
            "sleeves": {"A": "risk_adjusted20", "B": "api_first"},
            "cadence_odd_sessions": cadence,
            "lookback_completed_sessions": lookback,
            "candidate_weights_sleeve_a": list(WEIGHTS),
            "selection": "at each scheduled entry, use only the preceding completed lookback window; among weights with positive trailing annualized return, trailing drawdown better than -12%, and positive Sharpe, choose maximum trailing Sharpe; otherwise use 50/50",
            "warmup": "use 50/50 until a complete trailing lookback is available",
            "allocation": "reset sleeve capital proportions only at each scheduled rebalance; within each cadence interval, sleeve equity weights drift with realized returns",
            "transaction_costs": "baseline sleeve curves include standard stated fees; 0/5/10bp per side are stressed at inferred strategy trade entries and last active days; no separate transfer fee is added",
            "period_comparison": "portfolio capital resets to 50/50 at the start of each reported period; the validation period still uses only prior historical returns when making subsequent dynamic weight decisions",
            "causality": "each allocation decision uses returns strictly before that decision date; no same-day or future return selects the target",
            "selection_period": "rule and weight grid fixed in advance; 2025 is walk-forward calibration diagnostic, 2026 is inspected diagnostic and not an untouched holdout",
            "deployment": "research candidate only; do not replace dashboard production strategy",
        },
        "cost_sensitivity": cost_results,
    }
    (output_dir / "rolling_blend_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-a", type=Path, required=True)
    parser.add_argument("--calibration-b", type=Path, required=True)
    parser.add_argument("--validation-a", type=Path, required=True)
    parser.add_argument("--validation-b", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cadence", type=int, default=9)
    parser.add_argument("--lookback", type=int, default=63)
    args = parser.parse_args()
    report = run(args.calibration_a, args.calibration_b,
                 args.validation_a, args.validation_b,
                 args.output_dir, args.cadence, args.lookback)
    print(json.dumps(report["cost_sensitivity"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
