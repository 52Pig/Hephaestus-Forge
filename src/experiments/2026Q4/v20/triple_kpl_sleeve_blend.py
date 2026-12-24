"""Evaluate diversified three-sleeve KPL portfolios under cost stress."""
from __future__ import annotations

import argparse
import csv
import itertools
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
    METHODS,
    _evaluate_pair,
    _curve_path,
    _passes_target,
)


WEIGHT_VECTORS = (
    (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    (0.50, 0.25, 0.25),
    (0.25, 0.50, 0.25),
    (0.25, 0.25, 0.50),
)


def combine_sleeves(curves: list[tuple[list[str], np.ndarray, np.ndarray]],
                    weights: tuple[float, ...], cadence: int,
                    extra_bps: float = 0.0
                    ) -> tuple[list[str], np.ndarray, np.ndarray, dict]:
    if len(curves) != 3 or len(weights) != 3:
        raise ValueError("exactly three sleeve curves and three weights are required")
    if any(weight <= 0 for weight in weights) or not np.isclose(sum(weights), 1.0):
        raise ValueError("sleeve weights must be positive and sum to one")
    dates = curves[0][0]
    if any(curve[0] != dates for curve in curves[1:]):
        raise ValueError("all sleeve curves must use the same daily calendar")

    sleeve_equities = []
    active_arrays = []
    trade_counts = []
    entry_arrays = []
    for _, returns, active in curves:
        adjusted = add_execution_costs(returns, active, extra_bps, cadence)
        sleeve_equities.append(np.cumprod(1.0 + adjusted))
        active_arrays.append(np.asarray(active, dtype=bool))
        entries, _ = _trade_boundaries(active, cadence)
        entry_arrays.append(entries)
        trade_counts.append(_trade_count(active, cadence))

    portfolio_equity = sum(
        weight * equity for weight, equity in zip(weights, sleeve_equities))
    returns = np.empty_like(portfolio_equity)
    returns[0] = portfolio_equity[0] - 1.0
    returns[1:] = portfolio_equity[1:] / portfolio_equity[:-1] - 1.0
    exposure = sum(
        weight * active.astype(float)
        for weight, active in zip(weights, active_arrays))
    union_entries = np.logical_or.reduce(entry_arrays)
    metrics = summarize(
        returns,
        exposure,
        0,
        0,
        int(union_entries.sum()),
    )
    metrics.pop("trades_sleeve_a")
    metrics.pop("trades_sleeve_b")
    metrics.pop("sleeve_entries_total")
    metrics["sleeve_entry_counts"] = trade_counts
    metrics["sleeve_entries_total"] = sum(trade_counts)
    return dates, returns, exposure, metrics


def _candidate_key(row: dict) -> tuple[float, float, float, tuple[str, ...], tuple[float, ...]]:
    metrics = row["calibration_10bp"]
    return (
        -metrics["max_drawdown"],
        -metrics["sharpe"],
        -metrics["annualized_return"],
        tuple(row["sleeves"]),
        tuple(row["weights"]),
    )


def _write_daily(path: Path, dates: list[str], returns: np.ndarray,
                 exposure: np.ndarray) -> None:
    equity = 1.0
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["date", "daily_return", "equity",
                        "weighted_invested_exposure"],
        )
        writer.writeheader()
        for date, value, invested in zip(dates, returns, exposure):
            equity *= 1.0 + float(value)
            writer.writerow({"date": date, "daily_return": float(value),
                             "equity": equity,
                             "weighted_invested_exposure": float(invested)})


def run(calibration_dir: Path, diagnostic_dir: Path, output_dir: Path,
        n_stocks: int = 5, stop: float = 0.010,
        cadence: int = 9) -> dict:
    if cadence < 1 or cadence % 2 == 0:
        raise ValueError("cadence must be a positive odd session count")
    calibration = {
        method: read_curve(_curve_path(calibration_dir, method, n_stocks, stop))
        for method in METHODS
    }
    diagnostic = {
        method: read_curve(_curve_path(diagnostic_dir, method, n_stocks, stop))
        for method in METHODS
    }
    calibration_dates = next(iter(calibration.values()))[0]
    diagnostic_dates = next(iter(diagnostic.values()))[0]
    if any(curve[0] != calibration_dates for curve in calibration.values()):
        raise ValueError("calibration curves must share a common daily calendar")
    if any(curve[0] != diagnostic_dates for curve in diagnostic.values()):
        raise ValueError("diagnostic curves must share a common daily calendar")

    rows = []
    for sleeves in itertools.combinations(METHODS, 3):
        for weights in WEIGHT_VECTORS:
            row = {"sleeves": sleeves, "weights": weights, "costs": {}}
            for cost in COST_LEVELS_BPS:
                _, _, _, cal_metrics = combine_sleeves(
                    [calibration[name] for name in sleeves], weights,
                    cadence, cost)
                _, _, _, val_metrics = combine_sleeves(
                    [diagnostic[name] for name in sleeves], weights,
                    cadence, cost)
                row["costs"][f"{int(cost)}bp"] = {
                    "calibration": cal_metrics,
                    "diagnostic": val_metrics,
                }
                row[f"calibration_{int(cost)}bp"] = cal_metrics
                row[f"diagnostic_{int(cost)}bp"] = val_metrics
            rows.append(row)

    eligible = [row for row in rows
                if _passes_target(row["calibration_10bp"])]
    ranked = sorted(eligible, key=_candidate_key)
    selected = ranked[0] if ranked else None
    if selected is None:
        ranking = sorted(rows, key=_candidate_key)
    else:
        ranking = sorted(rows, key=lambda row: (
            not _passes_target(row["calibration_10bp"]), *_candidate_key(row)))

    def flatten(row: dict) -> dict:
        result = {
            "sleeves": " + ".join(row["sleeves"]),
            "weights": "/".join(f"{weight:.2%}" for weight in row["weights"]),
            "calibration_10bp_passes_target": _passes_target(row["calibration_10bp"]),
        }
        for period in ("calibration", "diagnostic"):
            for cost in COST_LEVELS_BPS:
                metrics = row[f"{period}_{int(cost)}bp"]
                for key in ("annualized_return", "max_drawdown", "sharpe",
                            "weighted_invested_day_ratio", "unique_rebalance_dates"):
                    result[f"{period}_{int(cost)}bp_{key}"] = metrics[key]
        return result

    output_dir.mkdir(parents=True, exist_ok=True)
    flat_rows = [flatten(row) for row in ranking]
    with (output_dir / "triple_sleeve_grid.csv").open(
            "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)

    if selected:
        for label, source, dates, period in (
            ("calibration", calibration, calibration_dates, "calibration"),
            ("diagnostic", diagnostic, diagnostic_dates, "diagnostic"),
        ):
            _, returns, exposure, _ = combine_sleeves(
                [source[name] for name in selected["sleeves"]],
                selected["weights"], cadence, 0.0)
            _write_daily(output_dir / f"selected_{label}_daily.csv",
                         dates, returns, exposure)

    baseline_comparison = {"sleeves": ["risk_adjusted20", "api_first"],
                           "weights": [0.75, 0.25], "costs": {}}
    for cost in COST_LEVELS_BPS:
        baseline_comparison["costs"][f"{int(cost)}bp"] = {}
        for period, source in (("calibration", calibration),
                               ("diagnostic", diagnostic)):
            metrics, _, _ = _evaluate_pair(
                source["risk_adjusted20"], source["api_first"],
                0.75, cadence, cost)
            baseline_comparison["costs"][f"{int(cost)}bp"][period] = metrics

    report = {
        "protocol": {
            "sleeve_methods": list(METHODS),
            "weight_vectors": [list(weights) for weights in WEIGHT_VECTORS],
            "candidate_count": len(rows),
            "cost_levels_bps_per_side": list(COST_LEVELS_BPS),
            "calibration_period": [calibration_dates[0], calibration_dates[-1]],
            "diagnostic_period": [diagnostic_dates[0], diagnostic_dates[-1]],
            "n_stocks": n_stocks,
            "single_stock_stop": stop,
            "rebalance_cadence_odd_sessions": cadence,
            "selection": "calibration period only; pass annualized return >30%, max drawdown >-12%, Sharpe >1 at 10bp/side; rank by drawdown buffer, Sharpe, then annualized return",
            "causality": "fixed allocations; sleeve strategy signals are point-in-time; diagnostic period is not used to choose candidates",
            "validation_status": "2026 diagnostic period has been inspected and is not an untouched holdout",
            "long_history_limit": "real theme heat and historical theme membership are unavailable for 2017-2023",
        },
        "eligible_count": len(eligible),
        "selected": selected,
        "baseline_reference": baseline_comparison,
        "top_20": [flatten(row) for row in ranking[:20]],
        "go_live": False,
    }
    (output_dir / "triple_sleeve_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# KPL 三袖套组合搜索报告（2026-10-26）", "",
        f"共评估 {len(rows)} 个三袖套分配；2025 年 10bp/边后通过目标门槛 {len(eligible)} 个。",
        "2026 仅作已查看过的诊断段，不参与选择，也不是未触碰留出集。仅为研究候选，不替换生产策略。", "",
        "|排名|组合|权重|2025 年化|2025 回撤|2025 夏普|2025 10bp 年化|2025 10bp 回撤|2025 10bp 夏普|投入比例|2026 年化|2026 回撤|2026 夏普|2026 10bp 年化|",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(ranking[:20], 1):
        lines.append(
            f"|{index}|{' + '.join(row['sleeves'])}|"
            f"{'/'.join(f'{weight:.0%}' for weight in row['weights'])}|"
            f"{row['calibration_0bp']['annualized_return']:.2%}|"
            f"{row['calibration_0bp']['max_drawdown']:.2%}|"
            f"{row['calibration_0bp']['sharpe']:.2f}|"
            f"{row['calibration_10bp']['annualized_return']:.2%}|"
            f"{row['calibration_10bp']['max_drawdown']:.2%}|"
            f"{row['calibration_10bp']['sharpe']:.2f}|"
            f"{row['calibration_10bp']['weighted_invested_day_ratio']:.1%}|"
            f"{row['diagnostic_0bp']['annualized_return']:.2%}|"
            f"{row['diagnostic_0bp']['max_drawdown']:.2%}|"
            f"{row['diagnostic_0bp']['sharpe']:.2f}|"
            f"{row['diagnostic_10bp']['annualized_return']:.2%}|")
    if selected:
        lines.extend(["", "### 选中组合 0/5/10bp/边敏感性", "",
                      "|区间|0bp|5bp|10bp|", "|---|---:|---:|---:|"])
        for period, label in (("calibration", "2025 校准"),
                              ("diagnostic", "2026 诊断")):
            metrics = [selected["costs"][f"{int(cost)}bp"][period]
                       for cost in COST_LEVELS_BPS]
            lines.append(f"|{label}|" + "|".join(
                f"{item['annualized_return']:.2%} / {item['max_drawdown']:.2%} / {item['sharpe']:.2f}"
                for item in metrics) + "|")
        lines.extend([
            "",
            "### 与当前固定 75/25 组合比较",
            "",
            "|区间|组合|0bp/边|10bp/边|",
            "|---|---|---:|---:|",
        ])
        for period, label in (("calibration", "2025 校准"),
                              ("diagnostic", "2026 诊断")):
            for name, source in (
                ("三袖套校准候选", selected["costs"]),
                ("固定 risk_adjusted20 75% + api_first 25%",
                 baseline_comparison["costs"]),
            ):
                zero = source["0bp"][period]
                stressed = source["10bp"][period]
                lines.append(
                    f"|{label}|{name}|"
                    f"{zero['annualized_return']:.2%} / {zero['max_drawdown']:.2%} / {zero['sharpe']:.2f}|"
                    f"{stressed['annualized_return']:.2%} / {stressed['max_drawdown']:.2%} / {stressed['sharpe']:.2f}|")
    lines.extend(["", "指标顺序：年化收益 / 最大回撤 / 夏普。三袖套收益为初始资金固定分配、现金留存且袖套间不日频再平衡。", ""])
    (output_dir / "KPL三袖套组合搜索报告_20261026.md").write_text(
        "\n".join(lines), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument("--diagnostic-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-stocks", type=int, default=5)
    parser.add_argument("--stop", type=float, default=0.010)
    parser.add_argument("--cadence", type=int, default=9)
    args = parser.parse_args()
    report = run(args.calibration_dir, args.diagnostic_dir, args.output_dir,
                 args.n_stocks, args.stop, args.cadence)
    chosen = report["selected"]
    print(json.dumps({
        "candidate_count": report["protocol"]["candidate_count"],
        "eligible_count": report["eligible_count"],
        "selected": None if chosen is None else {
            "sleeves": chosen["sleeves"],
            "weights": chosen["weights"],
            "calibration_10bp": chosen["calibration_10bp"],
            "diagnostic_10bp": chosen["diagnostic_10bp"],
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
