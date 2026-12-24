"""V20 backtest entry with holding buffer and turnover cap."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from portfolio_constraints import apply_min_holding_period, cap_target_turnover, select_with_buffer


def market_exposure_scale(regime: dict | None, mode: str = "none",
                          floor: float = 0.35, sensitivity: float = 4.0) -> float:
    """Return a past-only exposure scale for a portfolio risk overlay."""
    if mode not in {"none", "defensive", "daily_defensive",
                    "portfolio_drawdown", "combined_market_drawdown"}:
        raise ValueError(
            "exposure mode must be 'none', 'defensive', 'daily_defensive' "
            "'portfolio_drawdown' or 'combined_market_drawdown'"
        )
    if not 0.0 < floor <= 1.0 or sensitivity < 0.0:
        raise ValueError("invalid exposure overlay configuration")
    if mode == "none" or not regime:
        return 1.0
    if mode in {"portfolio_drawdown", "combined_market_drawdown"}:
        # The caller supplies the drawdown observed at the previous completed
        # close.  It is deliberately kept separate from market-regime fields:
        # no current-day close or future bar can affect this decision.
        drawdown = float(regime.get("portfolio_drawdown", 0.0))
        trigger = float(regime.get("portfolio_drawdown_trigger", 0.0))
        if not np.isfinite(drawdown) or drawdown >= 0.0:
            drawdown_scale = 1.0
        else:
            stress = min(1.0, max(0.0, -drawdown - trigger))
            drawdown_scale = float(max(floor, min(1.0, 1.0 - sensitivity * stress)))
        if mode == "portfolio_drawdown":
            return drawdown_scale
        market_scale = market_exposure_scale(
            regime, "daily_defensive", floor, sensitivity
        )
        return min(drawdown_scale, market_scale)
    return_20 = float(regime.get("return_20", 0.0))
    breadth_20 = float(regime.get("breadth_20", 0.5))
    if not np.isfinite(return_20) or not np.isfinite(breadth_20):
        return 1.0
    stress = max(0.0, -return_20) + 0.1 * max(0.0, 0.5 - breadth_20)
    return float(max(floor, min(1.0, 1.0 - sensitivity * stress)))


def _period_returns(rows: list[dict], initial_cash: float) -> tuple[dict, dict]:
    previous = initial_cash
    periods: dict[str, float] = {}
    for row in rows:
        daily = row["value"] / previous - 1.0 if previous > 0 else 0.0
        for key in (row["date"][:4], row["date"][:6]):
            periods[key] = periods.get(key, 1.0) * (1.0 + daily)
        previous = row["value"]
    return ({key: value - 1.0 for key, value in periods.items() if len(key) == 4},
            {key: value - 1.0 for key, value in periods.items() if len(key) == 6})


def run_detailed(days, initial_cash: float, top_k: int, max_turnover: float,
                 keep_rank: int, minimum_days: int = 5,
                 report_path: Path | None = None, rebalance_every: int = 1,
                 participation: float = 0.1, commission_rate: float = 0.0003,
                 stamp_tax_rate: float = 0.0005, transfer_rate: float = 0.00001,
                 exposure_mode: str = "none", exposure_floor: float = 0.35,
                 exposure_sensitivity: float = 4.0,
                 stale_mark_haircut_days: int | None = 20,
                 trailing_stop_pct: float | None = None,
                 drawdown_trigger_pct: float = 0.0) -> dict:
    # Keep execution mechanics in the proven V19 simulator and constrain targets here.
    import sys
    sys.path.insert(0, str(Path(__file__).parents[1] / "v19"))
    from execution_simulator import AShareExecutionSimulator, Order
    if rebalance_every <= 0:
        raise ValueError("rebalance_every must be positive")
    if participation <= 0 or commission_rate < 0 or stamp_tax_rate < 0 or transfer_rate < 0:
        raise ValueError("invalid execution cost or participation configuration")
    if stale_mark_haircut_days is not None and stale_mark_haircut_days <= 0:
        raise ValueError("stale_mark_haircut_days must be positive or None")
    if trailing_stop_pct is not None and not 0.0 < trailing_stop_pct < 1.0:
        raise ValueError("trailing_stop_pct must be between zero and one or None")
    if not 0.0 <= drawdown_trigger_pct < 1.0:
        raise ValueError("drawdown_trigger_pct must be in [0, 1)")
    sim = AShareExecutionSimulator(initial_cash, participation=participation,
                                   commission_rate=commission_rate,
                                   stamp_tax_rate=stamp_tax_rate,
                                   transfer_rate=transfer_rate)
    values, previous, report = [], initial_cash, []
    total_fills = total_rejected = 0
    rejection_reasons: dict[str, int] = {}
    held_since = {}
    last_marks = {}
    last_mark_dates = {}
    last_trade_dates = {}
    last_trade_day_numbers = {}
    high_watermarks = {}
    portfolio_high_watermark = initial_cash
    day_number = 0
    applied_exposure = 1.0
    stale_position_days = 0
    days_with_stale_positions = 0
    max_stale_mark_age_days = 0
    for day in days:
        # Walk-forward callers may change a predeclared portfolio shape at a
        # calendar boundary. Resolve it from the current day only; the
        # signal/factor policy is still responsible for deciding that value
        # from data available before the opening execution.
        settings = day.get("portfolio_settings", {})
        if not isinstance(settings, dict):
            raise ValueError("portfolio_settings must be a mapping")
        day_top_k = int(settings.get("top_k", top_k))
        day_keep_rank = int(settings.get("keep_rank", keep_rank))
        day_rebalance_every = int(settings.get("rebalance_every", rebalance_every))
        day_exposure_mode = str(settings.get("exposure_mode", exposure_mode))
        day_exposure_floor = float(settings.get("exposure_floor", exposure_floor))
        day_exposure_sensitivity = float(
            settings.get("exposure_sensitivity", exposure_sensitivity)
        )
        day_drawdown_trigger_pct = float(
            settings.get("drawdown_trigger_pct", drawdown_trigger_pct)
        )
        if day_top_k <= 0 or day_keep_rank < day_top_k or day_rebalance_every <= 0:
            raise ValueError("invalid per-day portfolio settings")
        # `previous` is the value marked at the prior completed session.  The
        # guard therefore knows only information that was available before the
        # current opening auction; the current bar is not consulted here.
        portfolio_drawdown = previous / max(portfolio_high_watermark, 1e-12) - 1.0
        scores = np.asarray(day["scores"], dtype=float)
        codes = day["codes"]
        bar_provider = day.get("bar_provider")
        if bar_provider is not None:
            # Large point-in-time feeds can provide just the bars needed for
            # today's signal universe and existing holdings.  Resolving the
            # mapping here keeps held-name marks/sells available without
            # constructing thousands of unused Bar objects per session.
            bars = bar_provider(set(codes) | set(sim.positions))
        else:
            bars = day["bars"]

        def buyable(code: str) -> bool:
            """Check only information observable at the T+1 open."""
            bar = bars.get(code)
            return bool(bar and not bar.suspended and bar.open > 0
                        and bar.volume > 0 and not bar.sell_queue_empty)

        fills = []
        stopped_codes = set()
        if trailing_stop_pct is not None:
            # This uses only the last completed bar's close. The sell is sent
            # to the current T+1 opening bar, never to the current close.
            for code, quantity in list(sim.positions.items()):
                if quantity <= 0:
                    continue
                mark = last_marks.get(code, 0.0)
                if mark > 0:
                    high_watermarks[code] = max(
                        high_watermarks.get(code, mark), mark
                    )
                high = high_watermarks.get(code, mark)
                if (high > 0 and mark > 0
                        and mark <= high * (1.0 - trailing_stop_pct)):
                    stopped_codes.add(code)
            stop_orders = [
                Order(code, "sell", sim.positions.get(code, 0), bars[code].open)
                for code in stopped_codes
                if code in bars and sim.positions.get(code, 0) > 0
                and bars[code].open > 0
            ]
            if stop_orders:
                fills.extend(sim.execute_many(stop_orders, bars))
        is_rebalance_day = day_number % day_rebalance_every == 0
        regime = day.get("market_regime")
        if day_exposure_mode in {"portfolio_drawdown", "combined_market_drawdown"}:
            regime = {"portfolio_drawdown": portfolio_drawdown,
                      "portfolio_drawdown_trigger": day_drawdown_trigger_pct,
                      **(day.get("market_regime", {})
                         if day_exposure_mode == "combined_market_drawdown" else {})}
        risk_scale = market_exposure_scale(
            regime, day_exposure_mode, day_exposure_floor,
            day_exposure_sensitivity,
        )
        if is_rebalance_day:
            ranked = [codes[i] for i in np.argsort(np.where(np.isfinite(scores), scores, -np.inf))[::-1]
                      if np.isfinite(scores[i]) and buyable(codes[i])
                      and codes[i] not in stopped_codes]
            held_codes = [code for code, quantity in sim.positions.items() if quantity > 0]
            selected = select_with_buffer(ranked, held_codes,
                                          day_top_k, day_keep_rank)
            selected = apply_min_holding_period(selected, held_since, day_number, minimum_days)
            selected = [code for code in selected if buyable(code)]
            applied_exposure = risk_scale
            raw_weights = day.get("allocation_weights", {})
            selected_weights = {
                code: (float(raw_weights.get(code, 1.0))
                       if np.isfinite(float(raw_weights.get(code, 1.0)))
                       and float(raw_weights.get(code, 1.0)) > 0 else 1.0)
                for code in selected
            }
            weight_total = sum(selected_weights.values())
            target = {
                code: previous * applied_exposure * selected_weights[code]
                / max(weight_total, 1e-12)
                for code in selected
            }
            current = {code: quantity * last_marks.get(code, bars[code].reference_price or bars[code].open)
                       for code, quantity in sim.positions.items() if code in bars}
            target = cap_target_turnover(current, target, previous, max_turnover)
            sells = [Order(code, "sell", max(0, sim.positions.get(code, 0) -
                              int(target.get(code, 0) / bars[code].open // sim.lot_size) * sim.lot_size),
                           bars[code].open) for code in list(sim.positions)
                     if sim.positions.get(code, 0) > 0 and code in bars
                     and bars[code].open > 0]
            sell_fills = sim.execute_many([order for order in sells if order.quantity], bars)
            buys = []
            planned_cash = sim.cash
            for code, value in target.items():
                if code not in bars or bars[code].open <= 0:
                    continue
                desired = int(value / max(bars[code].open, 1e-9) // sim.lot_size) * sim.lot_size
                quantity = max(0, desired - sim.positions.get(code, 0))
                affordable = int(planned_cash / (max(bars[code].open, 1e-9) * 1.00031) // sim.lot_size) * sim.lot_size
                quantity = min(quantity, affordable)
                if quantity:
                    buys.append(Order(code, "buy", quantity, bars[code].open))
                    planned_cash -= quantity * bars[code].open * 1.00031
            buy_fills = sim.execute_many(buys, bars)
            fills.extend(sell_fills + buy_fills)
        elif ((day_exposure_mode in {"daily_defensive", "combined_market_drawdown"}
               and risk_scale < applied_exposure)
              or day_exposure_mode == "portfolio_drawdown"):
            # De-risk immediately when the past-only overlay worsens. Exposure
            # is restored only on the scheduled rebalance day, so a temporary
            # market rebound cannot create an unscheduled buy.
            current = {code: quantity * last_marks.get(code, bars[code].reference_price or bars[code].open)
                       for code, quantity in sim.positions.items() if code in bars}
            current_value = sum(current.values())
            desired_value = previous * risk_scale
            if current_value > desired_value and current_value > 0:
                target_ratio = desired_value / current_value
                target = {code: value * target_ratio for code, value in current.items()}
                target = cap_target_turnover(current, target, previous, max_turnover)
                sells = [Order(code, "sell", max(0, sim.positions.get(code, 0) -
                                  int(target.get(code, 0) / max(bars[code].open, 1e-9) // sim.lot_size) * sim.lot_size),
                               bars[code].open)
                         for code in list(sim.positions)
                         if sim.positions.get(code, 0) > 0 and code in bars]
                fills = sim.execute_many([order for order in sells if order.quantity], bars)
                applied_exposure = risk_scale
        turnover = sum(fill.filled * fill.price for fill in fills) / max(previous, 1.0)
        total_fills += sum(fill.filled > 0 for fill in fills)
        total_rejected += sum(fill.filled == 0 for fill in fills)
        for fill in fills:
            rejection_reasons[fill.reason.value] = rejection_reasons.get(fill.reason.value, 0) + 1
        for code, quantity in sim.positions.items():
            if quantity > 0:
                held_since.setdefault(code, day_number)
        for code in list(held_since):
            if sim.positions.get(code, 0) <= 0:
                held_since.pop(code)
        for code, bar in bars.items():
            if bar.close > 0:
                last_marks[code] = bar.close
                last_mark_dates[code] = day["date"]
                if (not bar.suspended and bar.open > 0 and bar.close > 0
                        and bar.volume > 0):
                    last_trade_dates[code] = day["date"]
                    last_trade_day_numbers[code] = day_number
        for code, quantity in sim.positions.items():
            if quantity > 0 and last_marks.get(code, 0.0) > 0:
                high_watermarks[code] = max(
                    high_watermarks.get(code, last_marks[code]), last_marks[code]
                )
        for code in list(high_watermarks):
            if sim.positions.get(code, 0) <= 0:
                high_watermarks.pop(code)
        position_value = 0.0
        stale_mark_ages = {}
        stale_positions = []
        stale_haircut_codes = []
        stale_mark_haircut_value = 0.0
        for code, quantity in sim.positions.items():
            if quantity <= 0:
                continue
            last_trade_day = last_trade_day_numbers.get(code)
            age = day_number - last_trade_day if last_trade_day is not None else day_number + 1
            stale_mark_ages[code] = age
            max_stale_mark_age_days = max(max_stale_mark_age_days, age)
            mark = last_marks.get(code, 0.0)
            if age > 0:
                stale_position_days += 1
                stale_positions.append(code)
            if stale_mark_haircut_days is not None and age >= stale_mark_haircut_days:
                stale_mark_haircut_value += quantity * mark
                stale_haircut_codes.append(code)
                mark = 0.0
            position_value += quantity * mark
        if stale_positions:
            days_with_stale_positions += 1
        marked = sim.cash + position_value
        values.append(marked)
        report.append({"date": day["date"], "cash": sim.cash, "value": marked,
                       "positions_value": marked - sim.cash,
                       "market_regime": day.get("market_regime", {}),
                       "portfolio_drawdown": portfolio_drawdown,
                       "exposure_scale": applied_exposure,
                       "portfolio_settings": {
                           "top_k": day_top_k,
                           "keep_rank": day_keep_rank,
                           "rebalance_every": day_rebalance_every,
                           "exposure_mode": day_exposure_mode,
                           "exposure_floor": day_exposure_floor,
                           "exposure_sensitivity": day_exposure_sensitivity,
                           "drawdown_trigger_pct": day_drawdown_trigger_pct,
                       },
                       "turnover": turnover,
                       "positions": {code: quantity for code, quantity in sim.positions.items() if quantity > 0},
                       "mark_dates": {code: last_mark_dates.get(code) for code, quantity in sim.positions.items()
                                       if quantity > 0},
                       "last_trade_dates": {code: last_trade_dates.get(code) for code, quantity in sim.positions.items()
                                            if quantity > 0},
                       "stale_mark_ages": stale_mark_ages,
                       "stale_positions": stale_positions,
                       "stale_haircut_codes": stale_haircut_codes,
                       "stale_mark_haircut_value": stale_mark_haircut_value,
                       "filled": sum(fill.filled > 0 for fill in fills),
                       "rejected": sum(fill.filled == 0 for fill in fills),
                       "rejected_reasons": {fill.reason.value: sum(item.reason == fill.reason for item in fills)
                                            for fill in fills}})
        previous = marked
        portfolio_high_watermark = max(portfolio_high_watermark, marked)
        sim.next_trading_day()
        day_number += 1
    values_array = np.asarray(values, dtype=float)
    returns = values_array / np.concatenate(([initial_cash], values_array[:-1])) - 1.0 if values else np.array([])
    peak = np.maximum.accumulate(np.maximum(values_array, initial_cash)) if values else np.array([])
    drawdown = values_array / peak - 1.0 if values else np.array([])
    yearly, monthly = _period_returns(report, initial_cash)
    downside = returns[returns < 0]
    annualized_vol = float(np.std(returns) * np.sqrt(252)) if len(returns) else 0.0
    sortino = float(np.mean(returns) / (np.std(downside) + 1e-12) * np.sqrt(252)) if len(returns) else None
    max_dd = float(np.min(drawdown)) if len(drawdown) else 0.0
    calmar = float(((values[-1] / initial_cash) ** (252 / len(values)) - 1.0) / abs(max_dd)) if values and max_dd < 0 else None
    max_dd_duration = 0
    current_dd_duration = 0
    for dd in drawdown:
        current_dd_duration = current_dd_duration + 1 if dd < 0 else 0
        max_dd_duration = max(max_dd_duration, current_dd_duration)
    summary = {"days": len(values), "final_value": float(values[-1]) if values else initial_cash,
               "total_return": float(values[-1] / initial_cash - 1.0) if values else 0.0,
               "annualized_return": float((values[-1] / initial_cash) ** (252 / len(values)) - 1.0)
               if values and values[-1] > 0 else -1.0,
               "sharpe": float(np.mean(returns) / (np.std(returns) + 1e-12) * np.sqrt(252))
               if len(returns) else None,
               "max_drawdown": max_dd,
               "annualized_volatility": annualized_vol,
               "sortino": sortino,
               "calmar": calmar,
               "max_drawdown_duration_days": max_dd_duration,
               "best_day": float(np.max(returns)) if len(returns) else None,
               "worst_day": float(np.min(returns)) if len(returns) else None,
               "average_exposure": float(np.mean([row["positions_value"] / row["value"] if row["value"] > 0 else 0.0 for row in report])) if report else 0.0,
               "average_cash_ratio": float(np.mean([row["cash"] / row["value"] if row["value"] > 0 else 0.0 for row in report])) if report else 1.0,
               "stale_mark_haircut_days": stale_mark_haircut_days,
               "trailing_stop_pct": trailing_stop_pct,
               "portfolio_drawdown_guard": (
                   exposure_mode == "portfolio_drawdown"
                   or any(row["portfolio_settings"]["exposure_mode"]
                          == "portfolio_drawdown" for row in report)
               ),
               "portfolio_drawdown_trigger_pct": drawdown_trigger_pct,
               "stale_position_days": stale_position_days,
               "days_with_stale_positions": days_with_stale_positions,
               "max_stale_mark_age_days": max_stale_mark_age_days,
               "win_rate": float(np.mean(returns > 0)) if len(returns) else None,
               "avg_turnover": float(np.mean([row.get("turnover", 0.0) for row in report])) if report else 0.0,
               "total_filled": total_fills, "total_rejected": total_rejected,
               "rejection_rate": float(total_rejected / max(total_fills + total_rejected, 1)),
               "rejected_reasons": rejection_reasons, "yearly_returns": yearly,
               "monthly_returns": monthly}
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps({"summary": summary, "daily": report}, ensure_ascii=False), encoding="utf-8")
    return {"summary": summary, "daily": report, "values": values}


def run(days, initial_cash: float, top_k: int, max_turnover: float, keep_rank: int,
        minimum_days: int = 5, report_path: Path | None = None, rebalance_every: int = 1,
        participation: float = 0.1, commission_rate: float = 0.0003,
        stamp_tax_rate: float = 0.0005, transfer_rate: float = 0.00001,
        exposure_mode: str = "none", exposure_floor: float = 0.35,
        exposure_sensitivity: float = 4.0,
        stale_mark_haircut_days: int | None = 20,
        trailing_stop_pct: float | None = None,
        drawdown_trigger_pct: float = 0.0):
    return run_detailed(days, initial_cash, top_k, max_turnover, keep_rank,
                        minimum_days, report_path, rebalance_every, participation,
                        commission_rate, stamp_tax_rate, transfer_rate,
                        exposure_mode, exposure_floor, exposure_sensitivity,
                        stale_mark_haircut_days, trailing_stop_pct,
                        drawdown_trigger_pct)["values"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("feed", type=Path)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-turnover", type=float, default=0.5)
    parser.add_argument("--keep-rank", type=int, default=20)
    parser.add_argument("--minimum-days", type=int, default=5)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--rebalance-every", type=int, default=1)
    parser.add_argument("--participation", type=float, default=0.1)
    parser.add_argument("--commission-rate", type=float, default=0.0003)
    parser.add_argument("--stamp-tax-rate", type=float, default=0.0005)
    parser.add_argument("--transfer-rate", type=float, default=0.00001)
    parser.add_argument("--exposure-mode", choices=(
        "none", "defensive", "daily_defensive", "portfolio_drawdown",
        "combined_market_drawdown",
    ), default="none")
    parser.add_argument("--exposure-floor", type=float, default=0.35)
    parser.add_argument("--exposure-sensitivity", type=float, default=4.0)
    parser.add_argument("--stale-mark-haircut-days", type=int, default=20,
                        help="mark positions without a fresh traded close at zero after this many sessions")
    parser.add_argument("--trailing-stop-pct", type=float,
                        help="optional past-close high-watermark stop, e.g. 0.08")
    parser.add_argument("--drawdown-trigger-pct", type=float, default=0.0,
                        help="portfolio drawdown before reducing risk exposure")
    args = parser.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).parents[1] / "v19"))
    import portfolio_backtest as backtest
    result = run_detailed(backtest.load_days(args.feed), 1_000_000, args.top_k, args.max_turnover,
                          args.keep_rank, args.minimum_days, args.report, args.rebalance_every,
                          args.participation, args.commission_rate, args.stamp_tax_rate,
                          args.transfer_rate, args.exposure_mode, args.exposure_floor,
                          args.exposure_sensitivity, args.stale_mark_haircut_days,
                          args.trailing_stop_pct, args.drawdown_trigger_pct)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
