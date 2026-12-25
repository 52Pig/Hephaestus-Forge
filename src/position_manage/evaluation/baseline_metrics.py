"""Pure metrics for daily ledger records.

This module only summarizes supplied, already validated records. It never
reconstructs missing NAVs or treats an absent fill as a successful fill.
"""
from __future__ import annotations

from datetime import date
import math
from statistics import mean, stdev
from typing import Any, Iterable, Mapping


def _finite(value: Any, field: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def summarize_daily_records(records: Iterable[Mapping[str, Any]], *,
                            capacity_attribution: Mapping[str, Any] | None = None) -> dict[str, Any]:
    rows = list(records)
    if not rows:
        raise ValueError("at least one daily record is required")
    rows.sort(key=lambda row: (str(row["trade_date"]), str(row.get("decision_id", ""))))
    dates = [date.fromisoformat(str(row["trade_date"])) for row in rows]
    if len(set(dates)) != len(dates):
        raise ValueError("metrics require one record per trade_date")
    navs = [_finite(row["nav_after"], "nav_after") for row in rows]
    references = [_finite(row["nav_reference_before"], "nav_reference_before") for row in rows]
    if any(value <= 0 for value in navs + references):
        raise ValueError("NAV references and closing NAVs must be positive")
    daily_returns = []
    for index, (row, nav, reference) in enumerate(zip(rows, navs, references)):
        if index and not math.isclose(reference, navs[index - 1], rel_tol=1e-7, abs_tol=0.01):
            raise ValueError(f"NAV reference does not chain to previous record on {row['trade_date']}")
        observed = nav / reference - 1.0
        stored = _finite(row["reward_nav_return"], "reward_nav_return")
        if not math.isclose(observed, stored, rel_tol=1e-7, abs_tol=1e-7):
            raise ValueError(f"reward_nav_return does not reconcile on {row['trade_date']}")
        if observed <= -1.0:
            raise ValueError("daily return cannot be <= -100%")
        daily_returns.append(observed)
    path = [references[0], *navs]
    peaks = []
    peak = path[0]
    for nav in path:
        peak = max(peak, nav)
        peaks.append(peak)
    drawdowns = [nav / high - 1.0 for nav, high in zip(path, peaks)]
    n_sessions = len(daily_returns)
    cagr = math.exp(sum(math.log1p(value) for value in daily_returns) * 252.0 / n_sessions) - 1.0
    volatility = stdev(daily_returns) * math.sqrt(252.0) if len(daily_returns) > 1 else 0.0
    sharpe = mean(daily_returns) / stdev(daily_returns) * math.sqrt(252.0) \
        if len(daily_returns) > 1 and stdev(daily_returns) > 0 else 0.0
    risk = [row.get("execution_risk_metrics") or {} for row in rows]
    filled_turnover = [_finite(item["filled_turnover"], "filled_turnover") for item in risk]
    submitted_turnover = [_finite(item["submitted_turnover"], "submitted_turnover") for item in risk]
    active_turnover = [_finite(item["active_turnover"], "active_turnover") for item in risk]
    adv_max = []
    for item in risk:
        by_symbol = item["adv_participation_by_symbol"]
        values = [_finite(value, "adv_participation_by_symbol") for value in by_symbol.values()]
        adv_max.extend(values)
    exposures = [sum(_finite(position["weight"], "position.weight")
                     for position in row["actual_positions_after"].values()) for row in rows]
    peak_single_name = max((_finite(position["weight"], "position.weight")
                            for row in rows for position in row["actual_positions_after"].values()), default=0.0)
    industry_complete = True
    peak_industry = 0.0
    for row in rows:
        industry_by_symbol = row["projection_constraints"]["industry_by_symbol"]
        totals: dict[str, float] = {}
        for symbol, position in row["actual_positions_after"].items():
            industry = industry_by_symbol.get(symbol)
            if not industry:
                industry_complete = False
                continue
            totals[industry] = totals.get(industry, 0.0) + _finite(position["weight"], "position.weight")
        peak_industry = max(peak_industry, max(totals.values(), default=0.0))
    attribution_complete = (isinstance(capacity_attribution, Mapping)
                            and "eligible_target_gap_notional" in capacity_attribution
                            and "matched_filled_notional" in capacity_attribution)
    eligible = matched = None
    fill_ratio = None
    if attribution_complete:
        eligible = _finite(capacity_attribution["eligible_target_gap_notional"],
                           "eligible_target_gap_notional")
        matched = _finite(capacity_attribution["matched_filled_notional"],
                          "matched_filled_notional")
        if eligible < 0 or matched < 0:
            raise ValueError("capacity attribution notionals cannot be negative")
        fill_ratio = matched / eligible if eligible > 0 else None
    result = {
        "session_count": len(rows), "start_trade_date": dates[0].isoformat(),
        "end_trade_date": dates[-1].isoformat(), "start_nav": references[0],
        "end_nav": navs[-1], "net_cagr": cagr, "max_drawdown": abs(min(drawdowns)),
        "annualized_volatility": volatility, "sharpe": sharpe,
        "mean_active_turnover": mean(active_turnover), "peak_active_turnover": max(active_turnover),
        "submitted_turnover_total": sum(submitted_turnover),
        "mean_filled_turnover": mean(filled_turnover),
        "peak_adv_participation": max(adv_max, default=0.0),
        "peak_gross_exposure": max(exposures, default=0.0),
        "peak_single_name_weight": peak_single_name,
        "peak_industry_weight": peak_industry,
        "industry_weights_complete": industry_complete,
        "total_fee_cost_cny": sum(
            sum(_finite(fill.get("commission", 0), "fill.commission")
                + _finite(fill.get("stamp_tax", 0), "fill.stamp_tax")
                + _finite(fill.get("transfer_fee", 0), "fill.transfer_fee") for fill in row["fills"])
            for row in rows),
        "total_slippage_cost_cny": sum(sum(_finite(fill.get("slippage_cost", 0), "fill.slippage_cost")
                                            for fill in row["fills"]) for row in rows),
        "total_execution_cost_cny": sum(
            sum(_finite(fill.get("commission", 0), "fill.commission")
                + _finite(fill.get("stamp_tax", 0), "fill.stamp_tax")
                + _finite(fill.get("transfer_fee", 0), "fill.transfer_fee")
                + _finite(fill.get("slippage_cost", 0), "fill.slippage_cost") for fill in row["fills"])
            for row in rows),
        "filled_turnover_total": sum(filled_turnover),
        "eligible_target_gap_notional": eligible,
        "matched_filled_notional": matched,
        "capacity_attribution_complete": attribution_complete,
        "fill_ratio": fill_ratio,
        "t1_blocked_qty": sum(sum(int(item.get("qty", 0)) for item in row.get("t1_blocked", [])) for row in rows),
        "limit_blocked_qty": sum(sum(int(item.get("qty", 0)) for item in row.get("limit_blocked", [])) for row in rows),
        "unfilled_qty": sum(sum(int(item.get("remaining_qty", 0)) for item in row["unfilled"]) for row in rows),
        "deferred_qty": sum(sum(int(item.get("remaining_qty", 0)) for item in row["deferred"]) for row in rows),
        "daily_simple_returns": daily_returns,
    }
    return result


def check_stage1a_gates(metrics: Mapping[str, Any], *, max_drawdown: float = 0.15,
                        max_volatility: float = 0.15, min_sharpe: float = 0.60,
                        min_fill_ratio: float = 0.95, min_cagr: float = 0.0,
                        max_active_turnover: float = .20, max_gross_exposure: float = .80,
                        max_adv_participation: float = .02,
                        max_single_name_weight: float = .08,
                        max_industry_weight: float = .20) -> dict[str, Any]:
    """Return explicit gate results; missing fill ratio is a failure."""
    checks = {
        "minimum_net_cagr": float(metrics["net_cagr"]) > min_cagr,
        "max_drawdown": float(metrics["max_drawdown"]) <= max_drawdown,
        "annualized_volatility": float(metrics["annualized_volatility"]) <= max_volatility,
        "min_sharpe": float(metrics["sharpe"]) >= min_sharpe,
        "min_fill_ratio": metrics.get("fill_ratio") is not None and float(metrics["fill_ratio"]) >= min_fill_ratio,
        "max_active_turnover": float(metrics["peak_active_turnover"]) <= max_active_turnover,
        "max_gross_exposure": float(metrics["peak_gross_exposure"]) <= max_gross_exposure,
        "max_adv_participation": float(metrics["peak_adv_participation"]) <= max_adv_participation,
        "max_single_name_weight": float(metrics["peak_single_name_weight"]) <= max_single_name_weight,
        "industry_weights_complete": bool(metrics["industry_weights_complete"]),
        "max_industry_weight": float(metrics["peak_industry_weight"]) <= max_industry_weight,
    }
    if not metrics.get("capacity_attribution_complete", False):
        status = "INCOMPLETE"
    else:
        status = "PASS" if all(checks.values()) else "FAIL"
    return {"status": status, "checks": checks}


def paired_moving_block_bootstrap(strategy_returns: Iterable[float],
                                  baseline_returns: Iterable[float], *,
                                  block_length: int = 20, resamples: int = 10_000,
                                  seed: int = 20261025) -> dict[str, Any]:
    """Paired circular moving-block bootstrap of annualized CAGR differences."""
    import random
    candidate = [_finite(value, "strategy return") for value in strategy_returns]
    baseline = [_finite(value, "baseline return") for value in baseline_returns]
    if len(candidate) != len(baseline):
        raise ValueError("paired bootstrap return series must have equal length")
    n = len(candidate)
    if n < block_length or block_length < 1 or resamples < 1:
        raise ValueError("bootstrap requires at least one complete block and positive resamples")
    if any(value <= -1 for value in candidate + baseline):
        raise ValueError("bootstrap returns cannot be <= -100%")
    rng = random.Random(seed)
    differences = []
    blocks_needed = math.ceil(n / block_length)
    for _ in range(resamples):
        indices = []
        for _ in range(blocks_needed):
            start = rng.randrange(n)
            indices.extend((start + offset) % n for offset in range(block_length))
        indices = indices[:n]
        cagr_candidate = math.exp(sum(math.log1p(candidate[i]) for i in indices) * 252 / n) - 1
        cagr_baseline = math.exp(sum(math.log1p(baseline[i]) for i in indices) * 252 / n) - 1
        differences.append(cagr_candidate - cagr_baseline)
    differences.sort()
    def quantile(p: float) -> float:
        index = (len(differences) - 1) * p
        lower = math.floor(index)
        upper = math.ceil(index)
        if lower == upper:
            return differences[lower]
        return differences[lower] * (upper - index) + differences[upper] * (index - lower)
    return {"block_length": block_length, "resamples": resamples, "seed": seed,
            "ci_95_lower": quantile(0.025), "median": quantile(0.5),
            "ci_95_upper": quantile(0.975), "min": differences[0], "max": differences[-1]}


__all__ = ["summarize_daily_records", "check_stage1a_gates", "paired_moving_block_bootstrap"]
