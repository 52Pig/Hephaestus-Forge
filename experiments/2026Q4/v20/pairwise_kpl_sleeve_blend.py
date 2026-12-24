"""Search fixed two-sleeve KPL allocations without using validation returns.

The search is deliberately separate from the dashboard production strategy.  It
uses the 2025 period for candidate selection and reports 2026 only as a
diagnostic period.  All sleeve curves already use the same odd-session
rebalance protocol; this module only combines their daily equity curves.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
from typing import Iterable

from blend_kpl_daily_curves import (
    _trade_boundaries,
    _trade_count,
    add_execution_costs,
    combine_sleeves,
    read_curve,
    summarize,
)


METHODS = (
    "api_first",
    "momentum20",
    "momentum60_skip5",
    "risk_adjusted20",
    "low_volatility20",
    "liquidity20",
    "momentum_liquidity",
)
WEIGHTS = (0.25, 0.50, 0.75)
COST_LEVELS_BPS = (0.0, 5.0, 10.0)


def _curve_path(root: Path, method: str, n_stocks: int = 5,
                stop: float = 0.010) -> Path:
    return root / f"portfolio_daily_{method}_n{n_stocks}_stop{stop:.3f}.csv"


def _metric_row(metrics: dict) -> dict:
    return {
        "annualized_return": float(metrics["annualized_return"]),
        "max_drawdown": float(metrics["max_drawdown"]),
        "sharpe": float(metrics["sharpe"]),
        "weighted_invested_day_ratio": float(
            metrics["weighted_invested_day_ratio"]),
        "trading_days": int(metrics["trading_days"]),
        "sleeve_entries_total": int(metrics["sleeve_entries_total"]),
        "unique_rebalance_dates": int(metrics["unique_rebalance_dates"]),
    }


def _check_same_calendar(curves: dict[str, tuple[list[str], object, object]]) -> list[str]:
    calendars = [dates for dates, _, _ in curves.values()]
    if not calendars:
        raise ValueError("at least one curve is required")
    first = calendars[0]
    if any(calendar != first for calendar in calendars[1:]):
        raise ValueError("all sleeve curves must use the same daily calendar")
    return first


def _evaluate_pair(curve_a: tuple[list[str], object, object],
                    curve_b: tuple[list[str], object, object],
                    weight_a: float, cadence: int,
                    extra_bps: float = 0.0) -> tuple[dict, object, object]:
    dates_a, returns_a, active_a = curve_a
    dates_b, returns_b, active_b = curve_b
    if dates_a != dates_b:
        raise ValueError("pair curves must use the same daily calendar")
    adjusted_a = add_execution_costs(returns_a, active_a, extra_bps, cadence)
    adjusted_b = add_execution_costs(returns_b, active_b, extra_bps, cadence)
    combined, exposure = combine_sleeves(
        adjusted_a, active_a, adjusted_b, active_b, weight_a)
    entries_a, _ = _trade_boundaries(active_a, cadence)
    entries_b, _ = _trade_boundaries(active_b, cadence)
    metrics = summarize(
        combined,
        exposure,
        _trade_count(active_a, cadence),
        _trade_count(active_b, cadence),
        int((entries_a | entries_b).sum()),
    )
    return _metric_row(metrics), combined, exposure


def _passes_target(metrics: dict, sharpe_floor: float = 1.0) -> bool:
    return (
        metrics["annualized_return"] > 0.30
        and metrics["max_drawdown"] > -0.12
        and metrics["sharpe"] > sharpe_floor
    )


def _selection_key(row: dict) -> tuple[float, float, float, str, float]:
    """Rank using stressed calibration metrics, never diagnostic-period returns."""
    metrics = row["costs"]["10bp"]["calibration"]
    return (
        -metrics["max_drawdown"],
        -metrics["sharpe"],
        -metrics["annualized_return"],
        row["sleeve_a"],
        row["weight_sleeve_a"],
    )


def select_calibration_candidate(rows: Iterable[dict]) -> dict:
    rows = list(rows)
    eligible = [row for row in rows
                if _passes_target(row["costs"]["10bp"]["calibration"])]
    if not eligible:
        raise ValueError("no pairwise candidate passes the 10bp calibration target")
    return min(eligible, key=_selection_key)


def _write_daily_curve(path: Path, dates: list[str], returns: object,
                       exposure: object) -> None:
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
            writer.writerow({
                "date": date,
                "daily_return": float(value),
                "equity": equity,
                "weighted_invested_exposure": float(invested),
            })


def _flatten_row(row: dict) -> dict:
    output = {
        "sleeve_a": row["sleeve_a"],
        "sleeve_b": row["sleeve_b"],
        "weight_sleeve_a": row["weight_sleeve_a"],
        "weight_sleeve_b": row["weight_sleeve_b"],
        "calibration_0bp_passes_target": _passes_target(row["calibration_0bp"]),
        "calibration_10bp_passes_target": _passes_target(
            row["costs"]["10bp"]["calibration"]),
    }
    for period, key in (("calibration", "calibration_0bp"),
                        ("diagnostic", "diagnostic_0bp")):
        for metric in ("annualized_return", "max_drawdown", "sharpe",
                       "weighted_invested_day_ratio", "trading_days",
                       "sleeve_entries_total", "unique_rebalance_dates"):
            output[f"{period}_{metric}"] = row[key][metric]
    for cost in COST_LEVELS_BPS:
        cost_key = f"{int(cost)}bp"
        for period, source in (("calibration", row["costs"][cost_key]["calibration"]),
                               ("diagnostic", row["costs"][cost_key]["diagnostic"])):
            for metric in ("annualized_return", "max_drawdown", "sharpe"):
                output[f"{period}_{cost_key}_{metric}"] = source[metric]
            output[f"{period}_{cost_key}_passes_target"] = _passes_target(source)
    return output


def _markdown_report(report: dict) -> str:
    selected = report["selected_candidate"]
    baseline = report["baseline_reference"]["equivalent_search_row"]
    rows = report["ranked_calibration_candidates"][:10]
    lines = [
        "# KPL 两两袖套组合搜索报告（2026-10-26）",
        "",
        "## 结论",
        "",
        (f"按 2025 年校准期每边额外 10bp 成本后的目标筛选，入选候选 {report['eligible_calibration_count']} 个。"
         f"校准期最稳健候选为 **{selected['sleeve_a']} {selected['weight_sleeve_a']:.0%}"
         f" + {selected['sleeve_b']} {selected['weight_sleeve_b']:.0%}**。"),
        "2026 年只作诊断，未参与候选选择；结果不能视为未触碰的留出集。",
        "该搜索只产生研究候选，不自动替换看板生产策略。",
        "",
        "## 口径",
        "",
        f"- 组合：{len(METHODS)} 个选股袖套两两组合，权重 A/B = 25/75、50/50、75/25。",
        "- 每个袖套使用 5 只等权、单股 1% 止损、9 个交易日奇数调仓；组合层不做每日再平衡。",
        "- 候选筛选：只用 2025 校准期；每边额外 10bp 成本后要求年化收益 >30%、最大回撤 >-12%、夏普 >1；按回撤缓冲、夏普、年化收益排序。",
        "- 成本压力：在袖套已有费用之外，按每次袖套进场和最后持有日增加 0/5/10bp/边。",
        "- 没有使用未来收益选择权重；2017—2023 缺少真实历史题材热度与成员数据，不能据此声称五年以上真实题材回测。",
        "",
        "## 校准期排名前 10",
        "",
        "|排名|组合|权重 A/B|年化|回撤|夏普|10bp 年化|10bp 回撤|10bp 夏普|2026 年化|2026 回撤|2026 夏普|",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(rows, start=1):
        lines.append(
            f"|{index}|{row['sleeve_a']} + {row['sleeve_b']}|"
            f"{row['weight_sleeve_a']:.0%}/{row['weight_sleeve_b']:.0%}|"
            f"{row['calibration_annualized_return']:.2%}|"
            f"{row['calibration_max_drawdown']:.2%}|"
            f"{row['calibration_sharpe']:.2f}|"
            f"{row['calibration_10bp_annualized_return']:.2%}|"
            f"{row['calibration_10bp_max_drawdown']:.2%}|"
            f"{row['calibration_10bp_sharpe']:.2f}|"
            f"{row['diagnostic_annualized_return']:.2%}|"
            f"{row['diagnostic_max_drawdown']:.2%}|"
            f"{row['diagnostic_sharpe']:.2f}|")
    lines.extend([
        "",
        "## 选中候选的成本敏感性",
        "",
        "|区间|0bp/边|5bp/边|10bp/边|",
        "|---|---:|---:|---:|",
    ])
    for period, label in (("calibration", "2025 校准"),
                          ("diagnostic", "2026 诊断")):
        values = []
        for cost in COST_LEVELS_BPS:
            source = selected["costs"][f"{int(cost)}bp"][period]
            values.append(
                f"{source['annualized_return']:.2%} / "
                f"{source['max_drawdown']:.2%} / {source['sharpe']:.2f}")
        lines.append(f"|{label}|{'|'.join(values)}|")
    lines.extend([
        "",
        "## 与原固定 75/25 组合比较",
        "",
        "指标为年化收益 / 最大回撤 / 夏普。组合按 2025 的 10bp 压力结果选出，2026 仅用于观察；两者都不是独立未触碰的最终验证。",
        "",
        "|组合|区间|0bp/边|10bp/边|",
        "|---|---|---:|---:|",
    ])
    for strategy, row in (("两两搜索候选", selected),
                          ("固定 risk_adjusted20 75% + api_first 25%", baseline)):
        for period, label in (("calibration", "2025"),
                              ("diagnostic", "2026 诊断")):
            zero = row["costs"]["0bp"][period]
            stressed = row["costs"]["10bp"][period]
            lines.append(
                f"|{strategy}|{label}|"
                f"{zero['annualized_return']:.2%} / {zero['max_drawdown']:.2%} / {zero['sharpe']:.2f}|"
                f"{stressed['annualized_return']:.2%} / {stressed['max_drawdown']:.2%} / {stressed['sharpe']:.2f}|")
    lines.extend([
        "",
        "指标顺序均为：年化收益 / 最大回撤 / 夏普。2026 结果是诊断信息，不是选择依据。",
        "",
    ])
    return "\n".join(lines)


def run(calibration_dir: Path, diagnostic_dir: Path, output_dir: Path,
        n_stocks: int = 5, stop: float = 0.010, cadence: int = 9) -> dict:
    if cadence < 1 or cadence % 2 == 0:
        raise ValueError("cadence must be a positive odd session count")
    calibration = {}
    diagnostic = {}
    for method in METHODS:
        calibration[method] = read_curve(
            _curve_path(calibration_dir, method, n_stocks, stop))
        diagnostic[method] = read_curve(
            _curve_path(diagnostic_dir, method, n_stocks, stop))
    calibration_dates = _check_same_calendar(calibration)
    diagnostic_dates = _check_same_calendar(diagnostic)

    rows = []
    for sleeve_a, sleeve_b in itertools.combinations(METHODS, 2):
        pair_rows = []
        for weight_a in WEIGHTS:
            row = {
                "sleeve_a": sleeve_a,
                "sleeve_b": sleeve_b,
                "weight_sleeve_a": weight_a,
                "weight_sleeve_b": 1.0 - weight_a,
            }
            cal_metrics, _, _ = _evaluate_pair(
                calibration[sleeve_a], calibration[sleeve_b], weight_a,
                cadence, 0.0)
            val_metrics, _, _ = _evaluate_pair(
                diagnostic[sleeve_a], diagnostic[sleeve_b], weight_a,
                cadence, 0.0)
            row["calibration_0bp"] = cal_metrics
            row["diagnostic_0bp"] = val_metrics
            row["costs"] = {}
            for cost in COST_LEVELS_BPS:
                cal_cost, _, _ = _evaluate_pair(
                    calibration[sleeve_a], calibration[sleeve_b], weight_a,
                    cadence, cost)
                val_cost, _, _ = _evaluate_pair(
                    diagnostic[sleeve_a], diagnostic[sleeve_b], weight_a,
                    cadence, cost)
                row["costs"][f"{int(cost)}bp"] = {
                    "calibration": cal_cost,
                    "diagnostic": val_cost,
                }
            pair_rows.append(row)
            rows.append(row)

    selected = select_calibration_candidate(rows)
    ranked = sorted(
        [row for row in rows
         if _passes_target(row["costs"]["10bp"]["calibration"])],
        key=_selection_key,
    )
    all_ranked = sorted(
        rows,
        key=lambda row: (
            not _passes_target(row["costs"]["10bp"]["calibration"]),
            *_selection_key(row),
        ),
    )
    flat_rows = [_flatten_row(row) for row in ranked]
    all_flat_rows = [_flatten_row(row) for row in all_ranked]
    output_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = list(all_flat_rows[0]) if all_flat_rows else []
    with (output_dir / "pairwise_blend_grid.csv").open(
            "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_flat_rows)

    selected_flat = _flatten_row(selected)
    baseline = next(
        row for row in rows
        if row["sleeve_a"] == "api_first"
        and row["sleeve_b"] == "risk_adjusted20"
        and row["weight_sleeve_a"] == 0.25
    )
    for candidate_name, candidate in (("selected", selected),
                                      ("baseline", baseline)):
        for period, source_curves, dates in (
            ("calibration", calibration, calibration_dates),
            ("diagnostic", diagnostic, diagnostic_dates),
        ):
            _, combined, exposure = _evaluate_pair(
                source_curves[candidate["sleeve_a"]],
                source_curves[candidate["sleeve_b"]],
                candidate["weight_sleeve_a"], cadence, 0.0)
            _write_daily_curve(
                output_dir / f"{candidate_name}_{period}_daily.csv",
                dates, combined, exposure)

    report = {
        "protocol": {
            "methods": list(METHODS),
            "weights": list(WEIGHTS),
            "cost_levels_bps_per_side": list(COST_LEVELS_BPS),
            "calibration_period": [calibration_dates[0], calibration_dates[-1]],
            "diagnostic_period": [diagnostic_dates[0], diagnostic_dates[-1]],
            "n_stocks": n_stocks,
            "single_stock_stop": stop,
            "rebalance_cadence_odd_sessions": cadence,
            "selection": "2025 calibration only, after an additional 10bp per-side cost stress: annualized return >30%, MDD >-12%, Sharpe >1; rank by drawdown buffer, then Sharpe, then annualized return",
            "causality": "weights are frozen for each candidate; no diagnostic returns select the candidate; sleeve curves use point-in-time signals",
            "validation_status": "2026 is diagnostic only and is not an untouched holdout",
            "long_history_limit": "real KPL theme heat and historical membership data do not cover 2017-2023",
        },
        "candidate_count": len(rows),
        "eligible_calibration_count": len(ranked),
        "selected_candidate": selected,
        "selected_candidate_flat": selected_flat,
        "ranked_calibration_candidates": flat_rows,
        "baseline_reference": {
            "sleeve_a": "risk_adjusted20",
            "sleeve_b": "api_first",
            "weight_sleeve_a": 0.75,
            "weight_sleeve_b": 0.25,
            "equivalent_search_row": baseline,
            "is_dashboard_replacement": False,
        },
        "go_live": False,
    }
    (output_dir / "pairwise_blend_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "KPL两两袖套组合搜索报告_20261026.md").write_text(
        _markdown_report(report), encoding="utf-8")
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
    selected = report["selected_candidate"]
    print(json.dumps({
        "eligible_calibration_count": report["eligible_calibration_count"],
        "selected": {
            "sleeve_a": selected["sleeve_a"],
            "sleeve_b": selected["sleeve_b"],
            "weight_sleeve_a": selected["weight_sleeve_a"],
            "calibration_0bp": selected["calibration_0bp"],
            "diagnostic_0bp": selected["diagnostic_0bp"],
            "calibration_10bp": selected["costs"]["10bp"]["calibration"],
            "diagnostic_10bp": selected["costs"]["10bp"]["diagnostic"],
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
