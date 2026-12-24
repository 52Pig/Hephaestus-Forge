"""Evaluate stock selectors using as-of-date KPL theme constituents."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from download_kpl_selected_theme_members import select_daily_themes


METHODS = ("api_first", "momentum20", "momentum60_skip5",
           "risk_adjusted20", "low_volatility20", "liquidity20",
           "momentum_liquidity")


def is_rebalance_session(signal_idx: int, first_signal_idx: int,
                         cadence: int) -> bool:
    """Use actual trading-calendar distance, independent of filtered picks."""
    if cadence < 1 or cadence % 2 == 0:
        raise ValueError("cadence must be a positive odd session count")
    return (signal_idx - first_signal_idx) % cadence == 0


def first_calendar_signal_index(signal_dates, calendar_index: dict[str, int]) -> int:
    indices = [calendar_index[str(day)] for day in signal_dates
               if str(day) in calendar_index]
    if not indices:
        raise ValueError("no requested signal dates exist in the price calendar")
    return min(indices)


def select_rebalance_signal_indices(signal_indices, cadence: int, mode: str,
                                    first_signal_idx: int) -> set[int]:
    if cadence < 1 or cadence % 2 == 0:
        raise ValueError("cadence must be a positive odd session count")
    indices = sorted(set(int(index) for index in signal_indices))
    if mode == "fixed_calendar":
        return {index for index in indices
                if is_rebalance_session(index, first_signal_idx, cadence)}
    if mode == "next_eligible_after_cadence":
        selected = set()
        next_eligible = None
        for index in indices:
            if next_eligible is None or index >= next_eligible:
                selected.add(index)
                next_eligible = index + cadence
        return selected
    raise ValueError(f"unknown rebalance schedule mode: {mode}")


def filter_picks_by_signal_dates(picks: pd.DataFrame, filter_path: Path | None):
    if filter_path is None:
        return picks.copy(), len(picks)
    gate = pd.read_csv(filter_path, dtype={"date": str})
    if "date" not in gate.columns:
        raise ValueError("signal-date-filter CSV must contain a date column")
    selected_column = next((name for name in
                            ("selected", "rolling_gate_selected")
                            if name in gate.columns), None)
    if selected_column is None:
        raise ValueError(
            "signal-date-filter CSV must contain selected or rolling_gate_selected")
    gate["date"] = gate["date"].astype(str).str.replace(
        "-", "", regex=False).str.zfill(8)
    selected_mask = gate[selected_column].map(
        lambda value: str(value).strip().lower() in {"true", "1", "yes", "y"})
    selected_dates = set(gate.loc[selected_mask, "date"])
    return picks.loc[picks.date.isin(selected_dates)].copy(), len(selected_dates)


def _code(value) -> str:
    text = str(value).split(".")[0].strip()
    return text.zfill(6) if text.isdigit() else ""


def load_member_lists(member_dir: Path):
    manifest = pd.read_csv(member_dir / "manifest.csv", dtype={"date": str, "theme_code": str})
    if (manifest.status == "error").any():
        failed = manifest.loc[manifest.status == "error", "date"].astype(str).tolist()
        raise ValueError(f"historical theme-member fetch has failed dates: {failed[:10]}")
    result = {}
    for path in sorted((member_dir / "days").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        codes, names = [], {}
        for row in payload.get("members", []):
            if not isinstance(row, list) or not row:
                continue
            code = _code(row[0])
            if not code or code.startswith("801"):
                continue
            if code not in names:
                codes.append(code)
                names[code] = str(row[1]).strip() if len(row) > 1 else ""
        result[path.stem] = (str(payload["theme_code"]), float(payload["theme_probability"]), codes, names)
    return result


def _stock_history(path: Path | list[Path], dates: list[str]):
    paths = [path] if isinstance(path, Path) else list(path)
    frames = []
    for candidate in paths:
        if not candidate.exists():
            continue
        try:
            frame = pd.read_csv(
                candidate, usecols=lambda column: column in {
                    "date", "open", "low", "close", "amount", "adj_factor"},
                dtype={"date": str},
            )
        except (ValueError, pd.errors.ParserError):
            continue
        if {"date", "open", "close", "amount"}.issubset(frame.columns):
            frames.append(frame)
    if not frames:
        return None
    frame = pd.concat(frames, ignore_index=True)
    frame["date"] = frame.date.astype(str).str.replace("-", "", regex=False).str.zfill(8)
    frame = frame.drop_duplicates("date", keep="last").set_index("date").reindex(dates)
    factor = (pd.to_numeric(frame["adj_factor"], errors="coerce")
              if "adj_factor" in frame else pd.Series(1.0, index=frame.index))
    factor = factor.where(np.isfinite(factor) & (factor > 0), 1.0).to_numpy(dtype=np.float64)
    open_raw = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=np.float64)
    close_raw = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=np.float64)
    low_raw = (pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=np.float64)
               if "low" in frame else np.full(len(frame), np.nan, dtype=np.float64))
    amount = pd.to_numeric(frame["amount"], errors="coerce").to_numpy(dtype=np.float64)
    open_adj, close_adj = open_raw * factor, close_raw * factor
    low_adj = low_raw * factor
    log_ret = np.full(len(dates), np.nan, dtype=np.float64)
    valid = (np.isfinite(close_adj[1:]) & np.isfinite(close_adj[:-1]) &
             (close_adj[1:] > 0) & (close_adj[:-1] > 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ret[1:] = np.where(valid, np.log(close_adj[1:] / close_adj[:-1]), np.nan)
    log_ret[np.abs(np.expm1(log_ret)) > 0.35] = np.nan
    log_ret[~np.isfinite(log_ret)] = np.nan
    ret20 = np.expm1(pd.Series(log_ret).rolling(20, min_periods=18).sum()).to_numpy()
    ret60_skip5 = np.expm1(pd.Series(log_ret).shift(5).rolling(
        60, min_periods=54).sum()).to_numpy()
    vol20 = pd.Series(log_ret).rolling(20, min_periods=18).std(ddof=0).to_numpy()
    liq20 = np.log1p(pd.Series(amount).rolling(20, min_periods=15).mean()).to_numpy()
    return {
        "open": open_adj, "close": close_adj, "ret": log_ret,
        "low": low_adj,
        "momentum20": ret20, "momentum60_skip5": ret60_skip5,
        "volatility20": vol20, "liquidity20": liq20,
    }


def _net_return(history, signal_idx: int, horizon: int,
                buy_fee: float, sell_fee: float):
    entry_day, exit_day = signal_idx + 1, signal_idx + horizon
    if exit_day >= len(history["close"]):
        return None
    entry = history["open"][entry_day]
    exit_price = history["close"][exit_day]
    prev_close = history["close"][signal_idx]
    period_returns = history["ret"][entry_day:exit_day + 1]
    if (not np.isfinite(entry) or entry <= 0 or not np.isfinite(exit_price) or
            exit_price <= 0 or not np.isfinite(prev_close) or prev_close <= 0 or
            abs(entry / prev_close - 1.0) > 0.35 or
            not np.all(np.isfinite(period_returns))):
        return None
    gross = exit_price / entry - 1.0
    return (1.0 + gross) * (1.0 - buy_fee) * (1.0 - sell_fee) - 1.0


def _net_daily_path(history, signal_idx: int, horizon: int,
                    buy_fee: float, sell_fee: float, stop_loss: float = 0.0):
    """Execution-aligned daily return path whose product matches _net_return."""
    if not 0.0 <= stop_loss < 1.0:
        raise ValueError("stop_loss must be in [0, 1)")
    entry_day, exit_day = signal_idx + 1, signal_idx + horizon
    if exit_day >= len(history["close"]):
        return None
    entry = float(history["open"][entry_day])
    previous_close = float(history["close"][signal_idx])
    if (not np.isfinite(entry) or entry <= 0 or not np.isfinite(previous_close) or
            previous_close <= 0 or abs(entry / previous_close - 1.0) > 0.35):
        return None
    close = history["close"]
    low = history.get("low", np.full(len(close), np.nan, dtype=np.float64))
    stop_price = entry * (1.0 - stop_loss) if stop_loss > 0 else None
    daily = []
    previous = entry
    for offset, day in enumerate(range(entry_day, exit_day + 1)):
        day_open = float(history["open"][day])
        day_close = float(close[day])
        day_low = float(low[day])
        if not np.isfinite(day_open) or day_open <= 0 or not np.isfinite(day_close) or day_close <= 0:
            return None
        if offset > 0 and abs(day_close / previous - 1.0) > 0.35:
            return None
        stopped = (stop_price is not None and np.isfinite(day_low) and
                   day_low <= stop_price)
        fill = min(day_open, stop_price) if stopped else day_close
        factor = fill / (entry if offset == 0 else previous)
        if offset == 0:
            factor *= 1.0 - buy_fee
        if stopped or day == exit_day:
            factor *= 1.0 - sell_fee
        daily.append(factor - 1.0)
        if stopped:
            break
        previous = day_close
    return np.asarray(daily, dtype=np.float64)


def _portfolio_summary(daily_returns: np.ndarray, invested: np.ndarray,
                       trades: list[float], sessions_per_year: int = 252) -> dict:
    daily_returns = np.asarray(daily_returns, dtype=np.float64)
    invested = np.asarray(invested, dtype=bool)
    if daily_returns.ndim != 1 or invested.shape != daily_returns.shape:
        raise ValueError("daily_returns and invested must be matching 1D arrays")
    if not len(daily_returns):
        raise ValueError("portfolio period must contain at least one session")
    equity = np.cumprod(1.0 + daily_returns)
    peak = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    drawdown = equity / peak - 1.0
    volatility = float(np.std(daily_returns, ddof=0))
    sharpe = (float(np.mean(daily_returns) / volatility * np.sqrt(sessions_per_year))
              if volatility > 0 else 0.0)
    years = len(daily_returns) / sessions_per_year
    final_equity = float(equity[-1])
    return {
        "trades": int(len(trades)),
        "trading_days": int(len(daily_returns)),
        "active_trade_days": int(invested.sum()),
        "invested_day_ratio": float(invested.mean()),
        "total_return": final_equity - 1.0,
        "annualized_return": (final_equity ** (1.0 / years) - 1.0
                              if final_equity > 0 else -1.0),
        "max_drawdown_daily": float(drawdown.min()),
        "sharpe_daily": sharpe,
        "win_rate": float(np.mean(np.asarray(trades) > 0)) if trades else None,
        "mean_trade_return": float(np.mean(trades)) if trades else None,
    }


def _rank_percentile(values: np.ndarray):
    return pd.Series(values).rank(pct=True, method="average").to_numpy(dtype=np.float64)


def _metric_summary(returns):
    values = np.asarray(returns, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"trades": 0, "mean_net_return": None, "median_net_return": None,
                "win_rate": None, "profit_factor": None}
    gains = values[values > 0].sum()
    losses = -values[values < 0].sum()
    return {
        "trades": int(len(values)),
        "mean_net_return": float(values.mean()),
        "median_net_return": float(np.median(values)),
        "win_rate": float(np.mean(values > 0)),
        "profit_factor": float(gains / losses) if losses > 0 else None,
    }


def load_master_calendar(calendar_paths: list[Path] | Path | None,
                         price_dir: Path) -> list[str]:
    """Load a date union from JSON/CSV calendars, defaulting to the market index."""
    if isinstance(calendar_paths, Path):
        paths = [calendar_paths]
    else:
        paths = list(calendar_paths or [])
    if not paths:
        paths = [price_dir / "000001.csv"]
    dates = set()
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"calendar file does not exist: {path}")
        if path.suffix.lower() == ".json":
            values = json.loads(path.read_text(encoding="utf-8"))
        else:
            frame = pd.read_csv(path, dtype={"date": str})
            if "date" not in frame.columns:
                raise ValueError(f"calendar CSV lacks a date column: {path}")
            if "status" in frame.columns:
                frame = frame.loc[frame["status"].astype(str).str.lower() == "ok"]
            values = frame["date"].tolist()
        for value in values:
            date = str(value).replace("-", "").strip().zfill(8)
            if len(date) == 8 and date.isdigit():
                dates.add(date)
    if not dates:
        raise ValueError("calendar files contain no valid dates")
    return sorted(dates)


def union_supplement_price_dates(calendar: list[str],
                                 supplement_dirs: list[Path] | None) -> list[str]:
    """Include sessions present only in supplementary stock-price files."""
    dates = set(calendar)
    for supplement_dir in supplement_dirs or []:
        bars_dir = supplement_dir / "bars"
        if not bars_dir.is_dir():
            continue
        for path in bars_dir.glob("*.csv"):
            try:
                frame = pd.read_csv(path, usecols=["date"], dtype={"date": str})
            except (ValueError, pd.errors.ParserError):
                continue
            dates.update(frame["date"].astype(str).str.replace("-", "", regex=False)
                         .str.strip().str.zfill(8))
    return sorted(date for date in dates if len(date) == 8 and date.isdigit())


def evaluate(args):
    if args.horizon < 1 or args.horizon % 2 == 0:
        raise ValueError("horizon must be a positive odd trading-session count")
    all_requested_picks = select_daily_themes(args.scores, args.horizon)
    all_requested_picks = all_requested_picks.loc[
        (all_requested_picks.date >= args.start_date) &
        (all_requested_picks.date <= args.end_date)]
    requested_signal_days_before_probability_filter = int(len(all_requested_picks))
    picks, gate_selected_days = filter_picks_by_signal_dates(
        all_requested_picks, getattr(args, "signal_date_filter", None))
    if args.probability_floor > 0.0:
        picks = picks.loc[picks.model_probability >= args.probability_floor].copy()
    members = load_member_lists(args.members)
    master_calendar = load_master_calendar(
        getattr(args, "calendar", None), args.price_dir)
    calendar_paths = getattr(args, "calendar", None)
    if isinstance(calendar_paths, Path):
        calendar_paths = [calendar_paths]
    supplement_dirs = getattr(args, "supplement_dir", None)
    if isinstance(supplement_dirs, Path):
        supplement_dirs = [supplement_dirs]
    master_calendar = union_supplement_price_dates(master_calendar, supplement_dirs)
    full_date_index = {day: idx for idx, day in enumerate(master_calendar)}
    requested_signal_indices = [full_date_index[day]
                                for day in all_requested_picks.date
                                if day in full_date_index]
    first_idx = first_calendar_signal_index(
        all_requested_picks.date, full_date_index)
    pick_indices = [full_date_index[day] for day in picks.date
                    if day in full_date_index]
    if args.portfolio_rebalance_every < args.horizon:
        raise ValueError("portfolio-rebalance-every must be >= horizon to avoid overlapping trades")
    if args.portfolio_rebalance_every < 1 or args.portfolio_rebalance_every % 2 == 0:
        raise ValueError("portfolio-rebalance-every must be a positive odd session count")
    if (not args.portfolio_stock_counts or
            any(count < 1 or count % 2 == 0 for count in args.portfolio_stock_counts)):
        raise ValueError("portfolio-stock-counts must contain positive odd integers")
    if (not args.portfolio_stop_losses or
            any(not np.isfinite(loss) or loss < 0.0 or loss >= 1.0
                for loss in args.portfolio_stop_losses)):
        raise ValueError("portfolio-stop-losses must contain values in [0, 1)")
    # Keep the evaluation horizon anchored to the raw, unfiltered signal dates.
    # A gate may reject every late signal, but those dates are still cash days
    # and must remain in the return, drawdown, and Sharpe series.
    last_idx = max(requested_signal_indices)
    window_start = max(0, first_idx - 70)
    requested_end_indices = [full_date_index[day] for day in all_requested_picks.date
                             if day in full_date_index]
    last_requested_idx = max(requested_end_indices)
    window_end = min(len(master_calendar), last_requested_idx + args.horizon + 1)
    dates = master_calendar[window_start:window_end]
    date_index = {day: idx for idx, day in enumerate(dates)}
    first_signal_window_idx = first_idx - window_start
    pick_window_indices = [date_index[day] for day in picks.date
                           if day in date_index]
    rebalance_signal_indices = select_rebalance_signal_indices(
        requested_signal_indices, args.portfolio_rebalance_every,
        getattr(args, "rebalance_schedule", "fixed_calendar"), first_idx)
    rebalance_signal_indices = {index - window_start
                                for index in rebalance_signal_indices}
    rebalance_dates = {dates[index] for index in rebalance_signal_indices
                       if 0 <= index < len(dates)}
    candidate_codes = {code for day in picks.date
                       for code in members.get(day, ("", 0, [], {}))[2]}
    histories = {}
    for code in sorted(candidate_codes):
        paths = [args.price_dir / f"{code}.csv"]
        for supplement_dir in supplement_dirs or []:
            paths.append(supplement_dir / "bars" / f"{code}.csv")
        value = _stock_history(paths, dates)
        if value is not None:
            histories[code] = value
    buy_fee = args.commission + args.transfer
    sell_fee = args.commission + args.transfer + args.stamp_tax

    trades, skipped = [], []
    portfolio_candidates = {method: [] for method in METHODS}
    scheduled_signal_days = set()
    scheduled_tradeable_signal_days = set()
    for pick_position, pick in enumerate(picks.itertuples(index=False)):
        day = str(pick.date)
        if day in rebalance_dates:
            scheduled_signal_days.add(day)
        if day not in members:
            skipped.append({"date": day, "reason": "no_member_snapshot"})
            continue
        theme_code, _, member_codes, member_names = members[day]
        if str(pick.theme_code) != theme_code:
            skipped.append({"date": day, "reason": "theme_pick_mismatch"})
            continue
        signal_idx = date_index.get(day)
        if signal_idx is None or signal_idx + args.horizon >= len(dates):
            skipped.append({"date": day, "reason": "outside_price_calendar"})
            continue
        codes, features, outcomes = [], [], []
        for code in member_codes:
            history = histories.get(code)
            if history is None:
                continue
            row = [history[name][signal_idx] for name in (
                "momentum20", "momentum60_skip5", "volatility20", "liquidity20")]
            if not np.all(np.isfinite(row)):
                continue
            if row[3] < np.log1p(args.min_daily_amount):
                continue
            outcome = _net_return(history, signal_idx, args.horizon, buy_fee, sell_fee)
            if outcome is None:
                continue
            codes.append(code)
            features.append(row)
            outcomes.append(outcome)
        if not codes:
            skipped.append({"date": day, "reason": "no_tradeable_member_with_price_history"})
            continue
        if day in rebalance_dates:
            scheduled_tradeable_signal_days.add(day)
        matrix = np.asarray(features, dtype=np.float64)
        outcome = np.asarray(outcomes, dtype=np.float64)
        composite = _rank_percentile(matrix[:, 0]) + _rank_percentile(matrix[:, 3])
        ranked_members = {
            "api_first": np.arange(len(codes), dtype=np.int32),
            "momentum20": np.argsort(matrix[:, 0])[::-1],
            "momentum60_skip5": np.argsort(matrix[:, 1])[::-1],
            "risk_adjusted20": np.argsort(matrix[:, 0] / (matrix[:, 2] + 0.005))[::-1],
            "low_volatility20": np.argsort(matrix[:, 2]),
            "liquidity20": np.argsort(matrix[:, 3])[::-1],
            "momentum_liquidity": np.argsort(composite)[::-1],
        }
        selected = {method: int(order[0]) for method, order in ranked_members.items()}
        equal_weight = float(np.mean(outcome))
        for method, member_idx in selected.items():
            # Rebalance cadence is measured in actual trading-calendar
            # sessions, not in the ordinal position of filtered signals.
            if day in rebalance_dates:
                basket_paths = {}
                for stock_count in args.portfolio_stock_counts:
                    constituents = [int(i) for i in ranked_members[method][:stock_count]]
                    if len(constituents) != stock_count:
                        continue
                    for stop_loss in args.portfolio_stop_losses:
                        stock_paths = [
                            _net_daily_path(
                                histories[codes[i]], signal_idx, args.horizon,
                                buy_fee, sell_fee, stop_loss)
                            for i in constituents
                        ]
                        if any(path is None for path in stock_paths):
                            continue
                        basket = np.zeros(args.horizon, dtype=np.float64)
                        basket_active = np.zeros(args.horizon, dtype=bool)
                        for path in stock_paths:
                            basket[:len(path)] += path / len(stock_paths)
                            basket_active[:len(path)] = True
                        basket_paths[(stock_count, stop_loss)] = (basket, basket_active)
                if basket_paths:
                    portfolio_candidates[method].append({
                        "signal_date": day,
                        "theme_code": str(pick.theme_code),
                        "theme_probability": float(pick.model_probability),
                        "selected_stocks": [codes[int(i)] for i in ranked_members[method][:max(args.portfolio_stock_counts)]],
                        "entry_index": signal_idx + 1,
                        "paths": basket_paths,
                    })
            trades.append({
                "date": day, "theme_code": theme_code,
                "theme_probability": float(pick.model_probability),
                "method": method, "stock_code": codes[member_idx],
                "stock_name": member_names.get(codes[member_idx], ""),
                "net_return": float(outcome[member_idx]),
                "theme_equal_weight_net_return": equal_weight,
                "tradeable_members": len(codes),
                "momentum20": float(matrix[member_idx, 0]),
                "momentum60_skip5": float(matrix[member_idx, 1]),
                "volatility20": float(matrix[member_idx, 2]),
                "log_liquidity20": float(matrix[member_idx, 3]),
            })

    trade_frame = pd.DataFrame(trades)
    result_rows = []
    for method, group in trade_frame.groupby("method", sort=False):
        stats = _metric_summary(group.net_return)
        stats["method"] = method
        stats["mean_theme_equal_weight_return"] = float(group.theme_equal_weight_net_return.mean())
        stats["mean_excess_vs_theme_equal_weight"] = float(
            (group.net_return - group.theme_equal_weight_net_return).mean())
        result_rows.append(stats)

    portfolio_rows = []
    portfolio_curves = {}
    portfolio_trade_rows = []
    for method, candidates in portfolio_candidates.items():
        for stock_count in args.portfolio_stock_counts:
            for stop_loss in args.portfolio_stop_losses:
                portfolio_daily = np.zeros(len(dates), dtype=np.float64)
                portfolio_active = np.zeros(len(dates), dtype=bool)
                selected_trade_returns = []
                for candidate in candidates:
                    result_path = candidate["paths"].get((stock_count, stop_loss))
                    if result_path is None:
                        continue
                    path, active_path = result_path
                    start = int(candidate["entry_index"])
                    end = start + len(path)
                    active_end = start + len(active_path)
                    if np.any(portfolio_active[start:active_end] & active_path):
                        raise ValueError("selected portfolio trades overlap")
                    portfolio_daily[start:end] = path
                    portfolio_active[start:active_end] |= active_path
                    trade_return = float(np.prod(1.0 + path) - 1.0)
                    selected_trade_returns.append(trade_return)
                    portfolio_trade_rows.append({
                        "signal_date": candidate["signal_date"],
                        "entry_date": dates[start],
                        "exit_date": dates[min(active_end - 1, len(dates) - 1)],
                        "theme_code": candidate["theme_code"],
                        "theme_probability": candidate["theme_probability"],
                        "method": method, "stock_count": stock_count,
                        "stop_loss": stop_loss, "selected_stocks": ";".join(candidate["selected_stocks"][:stock_count]),
                        "net_return": trade_return,
                    })
                start_idx = next(i for i, date in enumerate(dates) if date >= args.start_date)
                end_idx = max(i for i, date in enumerate(dates)
                              if date <= args.end_date)
                daily = portfolio_daily[start_idx:end_idx + 1]
                active = portfolio_active[start_idx:end_idx + 1]
                stats = _portfolio_summary(daily, active, selected_trade_returns)
                stats["method"] = method
                stats["stock_count"] = stock_count
                stats["stop_loss"] = stop_loss
                stats["rebalance_every_odd_sessions"] = args.portfolio_rebalance_every
                stats["holding_horizon_odd_sessions"] = args.horizon
                portfolio_rows.append(stats)
                curve_key = f"{method}_n{stock_count}_stop{stop_loss:.3f}"
                portfolio_curves[curve_key] = {
                    "dates": dates[start_idx:end_idx + 1],
                    "daily_return": daily,
                    "equity": np.cumprod(1.0 + daily),
                    "invested": active,
                }

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    trade_frame.to_csv(output / "stock_trades.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(portfolio_trade_rows).to_csv(
        output / "portfolio_trades.csv", index=False, encoding="utf-8-sig")
    metrics = pd.DataFrame(result_rows).sort_values("mean_net_return", ascending=False)
    metrics.to_csv(output / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(portfolio_rows).sort_values(
        "annualized_return", ascending=False).to_csv(
            output / "portfolio_metrics.csv", index=False, encoding="utf-8-sig")
    for method, curve in portfolio_curves.items():
        pd.DataFrame(curve).to_csv(
            output / f"portfolio_daily_{method}.csv", index=False,
            encoding="utf-8-sig")
    pd.DataFrame(skipped).to_csv(output / "skipped_dates.csv", index=False, encoding="utf-8-sig")
    summary = {
        "signal_scores": str(args.scores.resolve()),
        "member_snapshots": str(args.members.resolve()),
        "price_dir": str(args.price_dir.resolve()),
        "supplement_dirs": [str(path.resolve())
                            for path in (supplement_dirs or [])],
        "calendar_start": master_calendar[0], "calendar_end": master_calendar[-1],
        "calendar_files": [str(path.resolve()) for path in (calendar_paths or [])],
        "price_window_start": dates[0], "price_window_end": dates[-1],
        "horizon_odd_trading_sessions": args.horizon,
        "requested_signal_days": int(len(picks)),
        "requested_signal_days_before_probability_filter":
            requested_signal_days_before_probability_filter,
        "signal_date_filter": (str(args.signal_date_filter.resolve())
                               if getattr(args, "signal_date_filter", None) else None),
        "signal_date_filter_selected_days": gate_selected_days,
        "probability_floor": args.probability_floor,
        "evaluated_signal_days": int(trade_frame.date.nunique()) if not trade_frame.empty else 0,
        "scheduled_rebalance_days": int(len(rebalance_dates)),
        "scheduled_signal_days_present": int(len(scheduled_signal_days)),
        "scheduled_tradeable_signal_days": int(len(scheduled_tradeable_signal_days)),
        "portfolio_curve_days": int(len(dates[start_idx:end_idx + 1])),
        "skipped_signal_days": int(len(skipped)),
        "candidate_stock_codes": int(len(candidate_codes)),
        "loaded_price_codes": int(len(histories)),
        "minimum_trailing_amount": args.min_daily_amount,
        "round_trip_fees": {"buy": buy_fee, "sell": sell_fee},
        "metrics": result_rows,
        "portfolio_metrics": portfolio_rows,
        "portfolio_rebalance_every_odd_sessions": args.portfolio_rebalance_every,
        "rebalance_schedule": getattr(args, "rebalance_schedule", "fixed_calendar"),
        "portfolio_stock_counts": args.portfolio_stock_counts,
        "portfolio_stop_losses": args.portfolio_stop_losses,
        "limitations": [
            "Historical index constituents are used as-of each signal date.",
            "Only dates with a complete signal-to-exit stock price path are included.",
            "All methods select one stock per predicted theme; theme equal-weight is a reference basket.",
            "Net returns include stated fee assumptions but not market impact or intraday stop execution.",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--members", type=Path, required=True)
    parser.add_argument("--price-dir", type=Path, required=True)
    parser.add_argument("--supplement-dir", type=Path, nargs="+", default=None)
    parser.add_argument("--calendar", type=Path, nargs="+", default=None,
                        help="optional JSON date list or CSV files with a date column; defaults to price-dir/000001.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--signal-date-filter", type=Path, default=None,
                        help="optional CSV with date and selected/rolling_gate_selected columns")
    parser.add_argument("--start-date", default="00000000")
    parser.add_argument("--end-date", default="99999999")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--portfolio-rebalance-every", type=int, default=5)
    parser.add_argument("--rebalance-schedule",
                        choices=["fixed_calendar", "next_eligible_after_cadence"],
                        default="fixed_calendar")
    parser.add_argument("--portfolio-stop-losses", type=float, nargs="+",
                        default=[0.0, 0.04, 0.06, 0.08])
    parser.add_argument("--portfolio-stock-counts", type=int, nargs="+",
                        default=[1, 3, 5])
    parser.add_argument("--min-daily-amount", type=float, default=10_000_000)
    parser.add_argument("--probability-floor", type=float, default=0.0)
    parser.add_argument("--commission", type=float, default=0.0003)
    parser.add_argument("--transfer", type=float, default=0.00001)
    parser.add_argument("--stamp-tax", type=float, default=0.0005)
    evaluate(parser.parse_args())
