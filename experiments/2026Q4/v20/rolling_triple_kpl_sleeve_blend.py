"""Causal rolling allocation across three frozen KPL strategy sleeves."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from blend_kpl_daily_curves import (
    _trade_boundaries,
    _trade_count,
    add_execution_costs,
    read_curve,
    summarize,
)
from pairwise_kpl_sleeve_blend import (
    COST_LEVELS_BPS,
    _curve_path,
    _evaluate_pair,
    _passes_target,
)
from triple_kpl_sleeve_blend import WEIGHT_VECTORS


BASKETS = {
    "drawdown_focus": ("api_first", "momentum60_skip5", "low_volatility20"),
    "balanced_risk": ("api_first", "risk_adjusted20", "low_volatility20"),
}
LOOKBACKS = (21, 45, 63, 81, 105)
FALLBACK_WEIGHTS = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


def _apply_targets(returns: np.ndarray, active: np.ndarray,
                   target_changes: dict[int, tuple[float, ...]],
                   initial_weights: tuple[float, ...] = FALLBACK_WEIGHTS,
                   capital_resets: dict[int, tuple[float, ...]] | None = None,
                   transfer_cost_bps: float = 0.0
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply targets before each day's return; weights drift between targets."""
    values = np.asarray(returns, dtype=np.float64)
    flags = np.asarray(active, dtype=bool)
    if values.ndim != 2 or values.shape[1] != 3 or flags.shape != values.shape:
        raise ValueError("returns and active flags must have shape (days, 3)")

    def validate(weights: tuple[float, ...]) -> None:
        if len(weights) != 3 or any(weight <= 0 for weight in weights):
            raise ValueError("each target must contain three positive weights")
        if not np.isclose(sum(weights), 1.0):
            raise ValueError("target weights must sum to one")

    validate(initial_weights)
    if transfer_cost_bps < 0:
        raise ValueError("transfer_cost_bps must be non-negative")
    for weights in target_changes.values():
        validate(weights)
    resets = capital_resets or {}
    for weights in resets.values():
        validate(weights)
    if any(index < 0 or index >= len(values) for index in target_changes):
        raise ValueError("target date is outside the return series")
    if any(index < 0 or index >= len(values) for index in resets):
        raise ValueError("capital reset date is outside the return series")

    capital = np.asarray(initial_weights, dtype=np.float64)
    returns_out = np.zeros(len(values), dtype=np.float64)
    exposure = np.zeros(len(values), dtype=np.float64)
    target_path = np.tile(capital, (len(values), 1))
    realized_path = np.zeros_like(target_path)
    for index in range(len(values)):
        if index in resets:
            capital = np.asarray(resets[index], dtype=np.float64)
            total_before = 1.0
        else:
            total_before = float(capital.sum())
        transaction_cost = 0.0
        if index in target_changes:
            current = float(capital.sum())
            old_weights = capital / current
            new_weights = np.asarray(target_changes[index], dtype=np.float64)
            turnover = float(np.abs(new_weights - old_weights).sum())
            transaction_cost = transfer_cost_bps / 10_000.0 * turnover
            capital = current * np.asarray(target_changes[index], dtype=np.float64)
            capital *= max(0.0, 1.0 - transaction_cost)
        total_before = float(capital.sum())
        weights = capital / total_before
        target_path[index] = target_changes.get(index, tuple(weights))
        realized_path[index] = weights
        exposure[index] = float(np.dot(weights, flags[index].astype(float)))
        returns_out[index] = float(np.dot(weights, values[index])) - transaction_cost
        capital *= 1.0 + values[index]
        if not np.isfinite(capital).all() or np.any(capital < 0) or capital.sum() <= 0:
            raise ValueError("combined sleeve capital must remain finite and positive")
    return returns_out, exposure, target_path, realized_path


def _candidate_metrics(history_returns: np.ndarray, history_active: np.ndarray,
                       weights: tuple[float, ...],
                       rebalance_offsets: tuple[int, ...],
                       transfer_cost_bps: float = 0.0) -> dict:
    changes = {index: weights for index in rebalance_offsets}
    daily, exposure, _, _ = _apply_targets(
        history_returns, history_active, changes, initial_weights=weights,
        transfer_cost_bps=transfer_cost_bps)
    return summarize(daily, exposure, 0, 0)


def select_past_weights(history_returns: np.ndarray, history_active: np.ndarray,
                        min_history: int, cadence: int,
                        rebalance_offsets: tuple[int, ...] | None = None,
                        candidates: tuple[tuple[float, ...], ...] = WEIGHT_VECTORS,
                        transfer_cost_bps: float = 0.0
                        ) -> tuple[tuple[float, ...], dict]:
    if len(history_returns) < min_history:
        return FALLBACK_WEIGHTS, {"warmup": True, "candidates": []}
    offsets = (tuple(range(1, len(history_returns), cadence))
               if rebalance_offsets is None else tuple(rebalance_offsets))
    if any(offset < 0 or offset >= len(history_returns) for offset in offsets):
        raise ValueError("a historical rebalance offset is outside the lookback")
    rows = []
    for weights in candidates:
        metrics = _candidate_metrics(history_returns, history_active,
                                     weights, offsets, transfer_cost_bps)
        rows.append({"weights": list(weights), **metrics})
    eligible = [row for row in rows
                if row["annualized_return"] > 0.0
                and row["max_drawdown"] > -0.12
                and row["sharpe"] > 0.0]
    if not eligible:
        return FALLBACK_WEIGHTS, {
            "warmup": False, "fallback": True, "candidates": rows,
        }
    selected = max(eligible, key=lambda row: (
        row["sharpe"], row["max_drawdown"], row["annualized_return"]))
    return tuple(selected["weights"]), {
        "warmup": False, "fallback": False, "selected": selected,
        "candidates": rows,
    }


def simulate_walk_forward(returns: np.ndarray, active: np.ndarray,
                          segment_starts: list[int], cadence: int,
                          lookback: int,
                          capital_reset_indices: tuple[int, ...] = (),
                          transfer_cost_bps: float = 0.0
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                     np.ndarray, list[dict]]:
    if cadence < 1 or cadence % 2 == 0:
        raise ValueError("cadence must be a positive odd session count")
    if lookback < 1:
        raise ValueError("lookback must be positive")
    values = np.asarray(returns, dtype=np.float64)
    flags = np.asarray(active, dtype=bool)
    if values.ndim != 2 or values.shape[1] != 3 or flags.shape != values.shape:
        raise ValueError("returns and active flags must have shape (days, 3)")
    if not segment_starts or segment_starts[0] != 0:
        raise ValueError("segment_starts must begin at zero")
    if segment_starts != sorted(set(segment_starts)) or segment_starts[-1] >= len(values):
        raise ValueError("segment_starts must be unique, ordered valid indexes")

    schedule = []
    for position, start in enumerate(segment_starts):
        end = segment_starts[position + 1] if position + 1 < len(segment_starts) else len(values)
        if end <= start:
            raise ValueError("segments must be non-empty")
        schedule.extend(range(start + 1, end, cadence))

    changes = {}
    decisions = []
    for index in schedule:
        start = max(0, index - lookback)
        history_rebalances = tuple(
            point - start for point in schedule if start <= point < index)
        weights, diagnostics = select_past_weights(
            values[start:index], flags[start:index], lookback, cadence,
            history_rebalances, transfer_cost_bps=transfer_cost_bps)
        changes[index] = weights
        decisions.append({
            "index": index,
            "history_start_index": start,
            "history_end_index_exclusive": index,
            "weights": list(weights),
            "warmup": diagnostics.get("warmup", False),
            "fallback": diagnostics.get("fallback", False),
            "candidate_metrics": diagnostics.get("candidates", []),
        })
    reset_map = {index: FALLBACK_WEIGHTS for index in capital_reset_indices}
    daily, exposure, targets, realized = _apply_targets(
        values, flags, changes, FALLBACK_WEIGHTS, reset_map, transfer_cost_bps)
    return daily, exposure, targets, realized, decisions


def _write_curve(path: Path, dates: list[str], daily: np.ndarray,
                 exposure: np.ndarray, targets: np.ndarray,
                 realized: np.ndarray) -> None:
    equity = 1.0
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["date", "daily_return", "equity", "weighted_invested_exposure",
                  "target_weight_a", "target_weight_b", "target_weight_c",
                  "realized_weight_a", "realized_weight_b", "realized_weight_c"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, date in enumerate(dates):
            equity *= 1.0 + float(daily[index])
            writer.writerow({
                "date": date,
                "daily_return": daily[index],
                "equity": equity,
                "weighted_invested_exposure": exposure[index],
                **{f"target_weight_{suffix}": targets[index, slot]
                   for slot, suffix in enumerate("abc")},
                **{f"realized_weight_{suffix}": realized[index, slot]
                   for slot, suffix in enumerate("abc")},
            })


def run(calibration_dir: Path, diagnostic_dir: Path, output_dir: Path,
        cadence: int = 9) -> dict:
    if cadence < 1 or cadence % 2 == 0:
        raise ValueError("cadence must be a positive odd session count")
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results = []
    for basket_name, methods in BASKETS.items():
        cal_curves = [read_curve(_curve_path(calibration_dir, method, 5, 0.010))
                      for method in methods]
        val_curves = [read_curve(_curve_path(diagnostic_dir, method, 5, 0.010))
                      for method in methods]
        cal_dates = cal_curves[0][0]
        val_dates = val_curves[0][0]
        if any(curve[0] != cal_dates for curve in cal_curves[1:]):
            raise ValueError("calibration sleeves must share a daily calendar")
        if any(curve[0] != val_dates for curve in val_curves[1:]):
            raise ValueError("diagnostic sleeves must share a daily calendar")
        if set(cal_dates).intersection(val_dates) or cal_dates[-1] >= val_dates[0]:
            raise ValueError("calibration and diagnostic periods must be chronological and disjoint")

        for lookback in LOOKBACKS:
            cost_result = {}
            per_cost_curves = {}
            for cost in COST_LEVELS_BPS:
                adjusted_cal = [add_execution_costs(curve[1], curve[2], cost, cadence)
                                for curve in cal_curves]
                adjusted_val = [add_execution_costs(curve[1], curve[2], cost, cadence)
                                for curve in val_curves]
                cal_returns = np.column_stack(adjusted_cal)
                val_returns = np.column_stack(adjusted_val)
                cal_active = np.column_stack([curve[2] for curve in cal_curves])
                val_active = np.column_stack([curve[2] for curve in val_curves])
                joined_returns = np.vstack([cal_returns, val_returns])
                joined_active = np.vstack([cal_active, val_active])
                n_cal = len(cal_dates)
                daily, exposure, targets, realized, decisions = simulate_walk_forward(
                    joined_returns, joined_active, [0, n_cal], cadence,
                    lookback, (n_cal,), transfer_cost_bps=cost)
                cal_entries = np.logical_or.reduce([
                    _trade_boundaries(active, cadence)[0] for active in cal_active.T])
                val_entries = np.logical_or.reduce([
                    _trade_boundaries(active, cadence)[0] for active in val_active.T])
                cal_trade_counts = [_trade_count(active, cadence)
                                    for active in cal_active.T]
                val_trade_counts = [_trade_count(active, cadence)
                                    for active in val_active.T]
                cal_metrics = summarize(
                    daily[:n_cal], exposure[:n_cal], 0, 0,
                    int(cal_entries.sum()))
                cal_metrics.pop("trades_sleeve_a")
                cal_metrics.pop("trades_sleeve_b")
                cal_metrics.pop("sleeve_entries_total")
                cal_metrics["sleeve_entry_counts"] = cal_trade_counts
                cal_metrics["sleeve_entries_total"] = sum(cal_trade_counts)
                val_metrics = summarize(
                    daily[n_cal:], exposure[n_cal:], 0, 0,
                    int(val_entries.sum()))
                val_metrics.pop("trades_sleeve_a")
                val_metrics.pop("trades_sleeve_b")
                val_metrics.pop("sleeve_entries_total")
                val_metrics["sleeve_entry_counts"] = val_trade_counts
                val_metrics["sleeve_entries_total"] = sum(val_trade_counts)
                cost_result[f"{int(cost)}bp"] = {
                    "calibration": cal_metrics,
                    "diagnostic": val_metrics,
                }
                if cost == 0.0:
                    per_cost_curves["calibration"] = (daily[:n_cal], exposure[:n_cal],
                                                        targets[:n_cal], realized[:n_cal])
                    per_cost_curves["diagnostic"] = (daily[n_cal:], exposure[n_cal:],
                                                       targets[n_cal:], realized[n_cal:])
                    decision_rows = decisions

            row = {
                "basket": basket_name,
                "methods": list(methods),
                "cadence": cadence,
                "lookback": lookback,
                "costs": cost_result,
                "calibration_10bp": cost_result["10bp"]["calibration"],
                "diagnostic_10bp": cost_result["10bp"]["diagnostic"],
                "decisions": decision_rows,
            }
            all_results.append(row)
            for period, dates in (("calibration", cal_dates),
                                  ("diagnostic", val_dates)):
                _write_curve(
                    output_dir / f"{basket_name}_l{lookback}_{period}_daily.csv",
                    dates, *per_cost_curves[period])

    eligible = [row for row in all_results
                if _passes_target(row["calibration_10bp"])]
    ranked = sorted(eligible, key=lambda row: (
        -row["calibration_10bp"]["max_drawdown"],
        -row["calibration_10bp"]["sharpe"],
        -row["calibration_10bp"]["annualized_return"],
    ))
    if not ranked:
        ranked = sorted(all_results, key=lambda row: (
            max(0, 0.30 - row["calibration_10bp"]["annualized_return"]),
            abs(row["calibration_10bp"]["max_drawdown"]),
            -row["calibration_10bp"]["sharpe"],
        ))
    selected = ranked[0]

    baseline_curves = {
        "calibration": (
            read_curve(_curve_path(calibration_dir, "risk_adjusted20", 5, 0.010)),
            read_curve(_curve_path(calibration_dir, "api_first", 5, 0.010)),
        ),
        "diagnostic": (
            read_curve(_curve_path(diagnostic_dir, "risk_adjusted20", 5, 0.010)),
            read_curve(_curve_path(diagnostic_dir, "api_first", 5, 0.010)),
        ),
    }
    baseline_reference = {"sleeves": ["risk_adjusted20", "api_first"],
                          "weights": [0.75, 0.25], "costs": {}}
    for cost in COST_LEVELS_BPS:
        baseline_reference["costs"][f"{int(cost)}bp"] = {}
        for period, curves in baseline_curves.items():
            metrics, _, _ = _evaluate_pair(curves[0], curves[1], 0.75,
                                            cadence, cost)
            baseline_reference["costs"][f"{int(cost)}bp"][period] = metrics

    table_rows = []
    for row in ranked:
        output = {"basket": row["basket"], "methods": " + ".join(row["methods"]),
                  "lookback": row["lookback"],
                  "calibration_10bp_passes_target": _passes_target(row["calibration_10bp"])}
        for period in ("calibration", "diagnostic"):
            for cost in COST_LEVELS_BPS:
                metrics = row["costs"][f"{int(cost)}bp"][period]
                for key in ("annualized_return", "max_drawdown", "sharpe",
                            "weighted_invested_day_ratio", "unique_rebalance_dates"):
                    output[f"{period}_{int(cost)}bp_{key}"] = metrics[key]
        table_rows.append(output)
    fields = list(table_rows[0])
    with (output_dir / "rolling_triple_grid.csv").open(
            "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table_rows)
    with (output_dir / "rolling_allocation_decisions.csv").open(
            "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "basket", "lookback", "date", "history_start", "history_end",
            "warmup", "fallback", "weights", "candidate_metrics",
        ])
        writer.writeheader()
        for row in all_results:
            cal_dates = read_curve(_curve_path(calibration_dir, row["methods"][0], 5, 0.010))[0]
            val_dates = read_curve(_curve_path(diagnostic_dir, row["methods"][0], 5, 0.010))[0]
            dates = cal_dates + val_dates
            for decision in row["decisions"]:
                writer.writerow({
                    "basket": row["basket"], "lookback": row["lookback"],
                    "date": dates[decision["index"]],
                    "history_start": dates[decision["history_start_index"]],
                    "history_end": dates[decision["history_end_index_exclusive"] - 1],
                    "warmup": decision["warmup"], "fallback": decision["fallback"],
                    "weights": json.dumps(decision["weights"]),
                    "candidate_metrics": json.dumps(
                        decision["candidate_metrics"], ensure_ascii=False),
                })

    report = {
        "protocol": {
            "baskets": {key: list(value) for key, value in BASKETS.items()},
            "lookbacks_completed_sessions": list(LOOKBACKS),
            "candidate_weight_vectors": [list(weights) for weights in WEIGHT_VECTORS],
            "cadence_odd_sessions": cadence,
            "calibration_period": [cal_dates[0], cal_dates[-1]],
            "diagnostic_period": [val_dates[0], val_dates[-1]],
            "selection": "choose among 10 predeclared basket/lookback policies by 2025 10bp calibration target gates, then prefer drawdown buffer, Sharpe, and return; at each rebalance select a weight vector using strictly prior completed returns",
            "causality": "each target is chosen before current-session returns from the preceding completed lookback; 2026 is not used to select the configuration",
            "cost_assumption": "0/5/10bp per side added to underlying sleeves at inferred entry and final active days, plus the same per-side bps multiplied by one-way sleeve-weight turnover at each dynamic rebalance",
            "limitations": "2026 has been previously inspected and is diagnostic only; genuine KPL heat/member history does not cover 2017-2023",
        },
        "candidate_count": len(all_results),
        "eligible_count": len(eligible),
        "selected": selected,
        "baseline_reference": baseline_reference,
        "ranked": table_rows,
        "go_live": False,
    }
    (output_dir / "rolling_triple_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# KPL 三袖套前推权重优化（2026-10-26）", "",
        f"共比较 {len(all_results)} 个预先固定的组合/窗口；2025 年 10bp/边后 {len(eligible)} 个达到目标。",
        "每个 9 日调仓点只使用前一交易日及更早已完成收益。2026 是诊断段，不是未触碰留出集；所有配置仅为研究候选。", "",
        "|排名|袖套|历史窗|2025 年化|2025 回撤|2025 夏普|2025 10bp|2026 年化|2026 回撤|2026 夏普|2026 10bp|",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(ranked, 1):
        cal0 = row["costs"]["0bp"]["calibration"]
        cal10 = row["costs"]["10bp"]["calibration"]
        val0 = row["costs"]["0bp"]["diagnostic"]
        val10 = row["costs"]["10bp"]["diagnostic"]
        lines.append(
            f"|{index}|{row['basket']} ({' + '.join(row['methods'])})|{row['lookback']}|"
            f"{cal0['annualized_return']:.2%} / {cal0['max_drawdown']:.2%} / {cal0['sharpe']:.2f}|"
            f"{cal10['max_drawdown']:.2%}|{cal10['sharpe']:.2f}|{cal10['annualized_return']:.2%}|"
            f"{val0['annualized_return']:.2%} / {val0['max_drawdown']:.2%} / {val0['sharpe']:.2f}|"
            f"{val10['max_drawdown']:.2%}|{val10['sharpe']:.2f}|{val10['annualized_return']:.2%}|")
    lines.extend([
        "", "## 选中配置的逐段成本压力", "",
        "|区间|0bp/边|5bp/边|10bp/边|", "|---|---:|---:|---:|",
    ])
    for period, label in (("calibration", "2025 校准"),
                          ("diagnostic", "2026 诊断")):
        values = [selected["costs"][f"{int(cost)}bp"][period]
                  for cost in COST_LEVELS_BPS]
        lines.append(f"|{label}|" + "|".join(
            f"{value['annualized_return']:.2%} / {value['max_drawdown']:.2%} / {value['sharpe']:.2f}"
            for value in values) + "|")
    lines.extend([
        "", "## 与当前固定 75/25 组合比较", "",
        "|区间|组合|0bp/边|10bp/边|", "|---|---|---:|---:|",
    ])
    for period, label in (("calibration", "2025 校准"),
                          ("diagnostic", "2026 诊断")):
        dynamic_zero = selected["costs"]["0bp"][period]
        dynamic_stress = selected["costs"]["10bp"][period]
        baseline_zero = baseline_reference["costs"]["0bp"][period]
        baseline_stress = baseline_reference["costs"]["10bp"][period]
        lines.append(
            f"|{label}|前推三袖套|"
            f"{dynamic_zero['annualized_return']:.2%} / {dynamic_zero['max_drawdown']:.2%} / {dynamic_zero['sharpe']:.2f}|"
            f"{dynamic_stress['annualized_return']:.2%} / {dynamic_stress['max_drawdown']:.2%} / {dynamic_stress['sharpe']:.2f}|")
        lines.append(
            f"|{label}|固定 risk_adjusted20 75% + api_first 25%|"
            f"{baseline_zero['annualized_return']:.2%} / {baseline_zero['max_drawdown']:.2%} / {baseline_zero['sharpe']:.2f}|"
            f"{baseline_stress['annualized_return']:.2%} / {baseline_stress['max_drawdown']:.2%} / {baseline_stress['sharpe']:.2f}|")
    lines.extend([
        "", "指标顺序：年化收益 / 最大回撤 / 夏普。动态权重在区间内随收益漂移，只在调仓点重设；未另计袖套间资金切换费。", "",
    ])
    (output_dir / "KPL三袖套前推权重优化报告_20261026.md").write_text(
        "\n".join(lines), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument("--diagnostic-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cadence", type=int, default=9)
    args = parser.parse_args()
    report = run(args.calibration_dir, args.diagnostic_dir,
                 args.output_dir, args.cadence)
    selected = report["selected"]
    print(json.dumps({
        "candidate_count": report["candidate_count"],
        "eligible_count": report["eligible_count"],
        "selected_basket": selected["basket"],
        "selected_lookback": selected["lookback"],
        "calibration_10bp": selected["calibration_10bp"],
        "diagnostic_10bp": selected["diagnostic_10bp"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
