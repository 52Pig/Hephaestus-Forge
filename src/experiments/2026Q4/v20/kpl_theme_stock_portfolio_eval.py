"""Evaluate baskets and risk controls from saved walk-forward theme signals."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kpl_theme_ml_walkforward import load_inputs, stock_scores  # noqa: E402


class PositionDataError(ValueError):
    """Raised when an entered position cannot be marked from the price data."""


def one_position_daily_returns(open_, low, close, prev_close, entry_t, exit_t,
                               stock_idx, stop_loss, commission, transfer, stamp_tax):
    entry = float(open_[entry_t, stock_idx])
    if not np.isfinite(entry) or entry <= 0 or not np.isfinite(prev_close) or prev_close <= 0:
        return None
    if abs(entry / float(prev_close) - 1.0) > 0.35:
        return None
    holding = np.zeros(exit_t - entry_t + 1, dtype=np.float64)
    active = np.zeros(exit_t - entry_t + 1, dtype=bool)
    buy_fee = commission + transfer
    sell_fee = commission + transfer + stamp_tax
    stop_price = entry * (1.0 - stop_loss) if stop_loss > 0 else None
    previous = entry
    for offset, day in enumerate(range(entry_t, exit_t + 1)):
        day_open = float(open_[day, stock_idx])
        day_close = float(close[day, stock_idx])
        if not np.isfinite(day_close) or day_close <= 0:
            raise PositionDataError(
                f"missing/nonpositive close while holding at day index {day}, stock index {stock_idx}")
        active[offset] = True
        if stop_price is not None:
            day_low = float(low[day, stock_idx])
            if (not np.isfinite(day_open) or day_open <= 0 or
                    not np.isfinite(day_low) or day_low <= 0):
                raise PositionDataError(
                    f"missing/nonpositive open or low while stop is active at day index {day}, "
                    f"stock index {stock_idx}")
        else:
            day_low = np.nan
        if stop_price is not None and day_low <= stop_price:
            # Daily bars cannot reveal intraday order; a touched stop is filled
            # at the stop, or at the worse opening price after a gap down.
            fill = min(day_open, stop_price)
            price_factor = fill / (entry if offset == 0 else previous)
            holding[offset] = price_factor * (1.0 - buy_fee if offset == 0 else 1.0) * (1.0 - sell_fee) - 1.0
            break
        if offset > 0 and abs(day_close / previous - 1.0) > 0.35:
            raise PositionDataError(
                f"close-to-close jump exceeds 35% while holding at day index {day}, "
                f"stock index {stock_idx}; verify source prices before evaluating")
        price_factor = day_close / (entry if offset == 0 else previous)
        fee_factor = (1.0 - buy_fee if offset == 0 else 1.0)
        if day == exit_t:
            fee_factor *= 1.0 - sell_fee
        holding[offset] = price_factor * fee_factor - 1.0
        previous = day_close
    return holding, active


def one_position_return(open_, high, low, close, prev_close, entry_t, exit_t,
                        stock_idx, stop_loss, commission, transfer, stamp_tax):
    """Compatibility helper returning the compounded holding-period return."""
    result = one_position_daily_returns(open_, low, close, prev_close, entry_t, exit_t,
                                        stock_idx, stop_loss, commission, transfer, stamp_tax)
    return None if result is None else float(np.prod(1.0 + result[0]) - 1.0)


def apply_realized_loss_outcomes(remaining: int, outcomes: list[float],
                                 cooldown_signals: int) -> int:
    """Arm a cooldown only when an outcome has reached its exit date."""
    if outcomes and any(result < 0.0 for result in outcomes):
        return max(remaining, cooldown_signals)
    return remaining


def consume_loss_cooldown(remaining: int) -> tuple[int, bool]:
    """Consume one signal slot from an already-armed cooldown."""
    if remaining > 0:
        return remaining - 1, True
    return 0, False


def external_member_candidates(score_map, date: str, theme: str, member_indices):
    scores = score_map.get((date, theme), {})
    indices = np.asarray([idx for idx in member_indices if idx in scores], dtype=np.int32)
    values = np.asarray([scores[idx] for idx in indices], dtype=np.float64)
    return indices, values


def scheduled_signal_dates(dates: list[str] | np.ndarray, signal_map,
                           start_date: str, end_date: str,
                           interval: int) -> list[str]:
    """Anchor rebalance slots to the full trading calendar, not signal availability."""
    if interval < 1:
        raise ValueError("rebalance interval must be positive")
    calendar = [date for date in dates if start_date <= date <= end_date]
    return [date for date in calendar[::interval] if date in signal_map]


def load_external_theme_stock_scores(path: Path, stock_codes: list[str]):
    frame = pd.read_csv(path, dtype={"date": str, "theme": str, "code": str})
    required = {"date", "theme", "code", "score"}
    if not required.issubset(frame.columns):
        raise ValueError(f"stock score file missing columns: {required - set(frame.columns)}")
    frame["date"] = frame["date"].str.zfill(8)
    frame["code"] = frame["code"].map(lambda value: str(value).split(".")[0].strip().zfill(6))
    frame["score"] = pd.to_numeric(frame["score"], errors="coerce")
    if frame.duplicated(["date", "theme", "code"]).any():
        raise ValueError("stock score file has duplicate date/theme/code rows")
    stock_index = {code: idx for idx, code in enumerate(stock_codes)}
    result = defaultdict(dict)
    for row in frame.itertuples(index=False):
        idx = stock_index.get(row.code)
        if idx is not None and np.isfinite(row.score):
            result[(row.date, row.theme)][idx] = float(row.score)
    return result


def portfolio_weights(volatilities: list[float], weighting: str) -> np.ndarray:
    """Build weights from trailing volatility estimates available at signal time."""
    if not volatilities:
        return np.asarray([], dtype=np.float64)
    if weighting == "equal":
        return np.full(len(volatilities), 1.0 / len(volatilities), dtype=np.float64)
    if weighting != "inverse_vol":
        raise ValueError(f"unknown portfolio weighting: {weighting}")
    values = np.asarray(volatilities, dtype=np.float64)
    inverse = 1.0 / (values + 0.005)
    inverse[~np.isfinite(inverse)] = 0.0
    if inverse.sum() <= 0:
        return np.full(len(volatilities), 1.0 / len(volatilities), dtype=np.float64)
    return inverse / inverse.sum()


def _theme_and_market_panels(stock_returns: np.ndarray, membership: csr_matrix):
    valid = np.isfinite(stock_returns)
    count = np.asarray((membership @ valid.astype(np.float32).T).T, dtype=np.float32)
    safe_count = np.maximum(count, 1.0)
    theme_mean = np.asarray((membership @ np.nan_to_num(stock_returns, nan=0.0).T).T,
                            dtype=np.float32) / safe_count
    theme_breadth = np.asarray((membership @ (valid & (stock_returns > 0)).astype(np.float32).T).T,
                              dtype=np.float32) / safe_count
    theme_log = np.log1p(np.clip(theme_mean, -0.95, None))
    theme_momentum = np.expm1(pd.DataFrame(theme_log).rolling(5, min_periods=5).sum().to_numpy())
    theme_positive_breadth = pd.DataFrame(theme_breadth).rolling(20, min_periods=20).mean().to_numpy()

    market_count = np.maximum(valid.sum(axis=1), 1)
    market_mean = np.nansum(stock_returns, axis=1) / market_count
    market_breadth = np.sum(valid & (stock_returns > 0), axis=1) / market_count
    market_momentum = np.expm1(pd.Series(np.log1p(np.clip(market_mean, -0.95, None)))
                               .rolling(20, min_periods=20).sum().to_numpy())
    market_positive_breadth = pd.Series(market_breadth).rolling(20, min_periods=20).mean().to_numpy()
    return theme_momentum, theme_positive_breadth, market_momentum, market_positive_breadth


def trailing_series_quantile(values: np.ndarray, quantile: float,
                             window: int = 252,
                             min_periods: int = 126) -> np.ndarray:
    """Prior-only rolling quantile; signal-day and future values are excluded."""
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between 0 and 1")
    return (pd.Series(values).shift(1)
            .rolling(window, min_periods=min_periods)
            .quantile(quantile).to_numpy(dtype=np.float64))


def evaluate(args):
    if args.hold_days < 1 or args.rebalance_every < args.hold_days:
        raise ValueError("hold-days must be positive and rebalance-every must be >= hold-days")
    if args.rebalance_every < args.hold_days:
        raise ValueError("rebalance-every must be at least hold-days so positions do not overlap")
    if args.loss_cooldown_signals < 0:
        raise ValueError("loss-cooldown-signals cannot be negative")
    signal_path = args.signal_dir / "daily_ml_top_theme.csv"
    signals = pd.read_csv(signal_path, dtype={"date": str})
    signals["date"] = signals["date"].astype(str).str.zfill(8)
    signal_map = {row.date: (str(row.theme), float(row.probability))
                  for row in signals.itertuples()}
    dates, themes, stocks, _, membership, prices, loaded = load_inputs(
        args.price_dir, args.mapping, args.supplement)
    external_scores = (load_external_theme_stock_scores(args.stock_score_file, stocks)
                       if args.stock_score_file else None)
    date_index = {date: i for i, date in enumerate(dates)}
    theme_index = {theme: i for i, theme in enumerate(themes)}
    probability_quantile_level = None
    if args.probability_quantile >= 0.0:
        probability_history = np.full(len(dates), np.nan, dtype=np.float64)
        for date, (_, probability) in signal_map.items():
            if date in date_index:
                probability_history[date_index[date]] = probability
        probability_quantile_level = trailing_series_quantile(
            probability_history, args.probability_quantile)
    stock_returns = np.full_like(prices["close"], np.nan)
    prev, cur = prices["close"][:-1], prices["close"][1:]
    valid = np.isfinite(prev) & np.isfinite(cur) & (prev > 0) & (cur > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = cur / np.where(valid, prev, 1.0) - 1.0
    valid &= np.isfinite(ret) & (np.abs(ret) <= 0.35)
    stock_returns[1:] = np.where(valid, ret, np.nan)
    (theme_momentum_5, theme_breadth_20,
     market_momentum_20, market_breadth_20) = _theme_and_market_panels(stock_returns, membership)
    market_momentum_quantile_level = None
    if args.market_momentum_quantile >= 0.0:
        market_momentum_quantile_level = trailing_series_quantile(
            market_momentum_20, args.market_momentum_quantile)
    themes_to_stocks = {i: membership.getrow(i).indices.tolist() for i in range(len(themes))}
    close, open_, low, amount = (prices[x] for x in ("close", "open", "low", "amount"))
    signal_dates = scheduled_signal_dates(
        dates, signal_map, args.start_date, args.end_date, args.rebalance_every)
    rows = []
    trade_paths = []
    entry_unfilled_candidates = 0
    attempted_candidate_slots = 0
    loss_cooldown_remaining = 0
    pending_outcomes: dict[int, list[float]] = {}
    for date in signal_dates:
        t = date_index[date]
        for exit_idx in [idx for idx in pending_outcomes if idx <= t]:
            loss_cooldown_remaining = apply_realized_loss_outcomes(
                loss_cooldown_remaining, pending_outcomes.pop(exit_idx),
                args.loss_cooldown_signals)
        loss_cooldown_remaining, skip_for_cooldown = consume_loss_cooldown(
            loss_cooldown_remaining)
        if skip_for_cooldown:
            continue
        theme, probability = signal_map[date]
        if probability < args.probability_floor:
            continue
        if (probability_quantile_level is not None and
                np.isfinite(probability_quantile_level[t]) and
                probability < probability_quantile_level[t]):
            continue
        theme_idx = theme_index.get(theme)
        if theme_idx is None:
            continue
        if args.market_breadth_floor > -1.0 and (
                not np.isfinite(market_breadth_20[t]) or market_breadth_20[t] < args.market_breadth_floor):
            continue
        if args.market_momentum_floor > -1.0 and (
                not np.isfinite(market_momentum_20[t]) or market_momentum_20[t] < args.market_momentum_floor):
            continue
        if market_momentum_quantile_level is not None:
            dynamic_floor = max(0.0, market_momentum_quantile_level[t])
            if (not np.isfinite(dynamic_floor) or not np.isfinite(market_momentum_20[t]) or
                    market_momentum_20[t] < dynamic_floor):
                continue
        if args.theme_breadth_floor > -1.0 and (
                not np.isfinite(theme_breadth_20[t, theme_idx]) or
                theme_breadth_20[t, theme_idx] < args.theme_breadth_floor):
            continue
        if args.theme_momentum_floor > -1.0 and (
                not np.isfinite(theme_momentum_5[t, theme_idx]) or
                theme_momentum_5[t, theme_idx] < args.theme_momentum_floor):
            continue
        next_t = t + 1
        exit_t = t + args.hold_days
        if exit_t >= len(dates):
            continue
        if external_scores is not None:
            candidate_idx, candidate_scores = external_member_candidates(
                external_scores, date, theme, themes_to_stocks[theme_idx])
        else:
            ranked = stock_scores(theme_idx, t, themes_to_stocks[theme_idx], close,
                                  stock_returns, amount)
            if args.stock_method not in ranked:
                continue
            candidate_idx, candidate_scores = ranked[args.stock_method]
        finite = np.isfinite(candidate_scores)
        candidate_idx, candidate_scores = candidate_idx[finite], candidate_scores[finite]
        if not len(candidate_idx):
            continue
        order = np.argsort(candidate_scores)[::-1][:args.stock_count]
        candidate_idx = candidate_idx[order]
        candidate_scores = candidate_scores[order]
        attempted_candidate_slots += len(candidate_idx)
        position_paths = []
        position_active = []
        # Assign target weights using only signal-date information. If a buy
        # cannot execute at T+1 open, that allocation stays in cash.
        position_volatilities = [
            float(np.nanstd(stock_returns[max(0, t - 19):t + 1, int(stock_idx)], ddof=0))
            for stock_idx in candidate_idx
        ]
        selected_codes = []
        candidate_codes = [stocks[int(stock_idx)] for stock_idx in candidate_idx]
        for stock_idx in candidate_idx:
            result = one_position_daily_returns(open_, low, close, close[t, stock_idx],
                                                next_t, exit_t, int(stock_idx), args.stop_loss,
                                                args.commission, args.transfer, args.stamp_tax)
            if result is None:
                # No executable T+1 entry: preserve its preset allocation in cash.
                # Holding-period data failures raise PositionDataError above;
                # they are never silently dropped and redistributed.
                entry_unfilled_candidates += 1
                position_paths.append(np.ones(exit_t - next_t + 1, dtype=np.float64))
                position_active.append(np.zeros(exit_t - next_t + 1, dtype=bool))
                continue
            path, active = result
            position_paths.append(np.cumprod(1.0 + path))
            position_active.append(active)
            selected_codes.append(stocks[int(stock_idx)])
        if not selected_codes:
            continue
        weights = portfolio_weights(position_volatilities, args.weighting)
        basket_nav = np.average(np.stack(position_paths), axis=0, weights=weights)
        basket_daily = np.r_[basket_nav[0] - 1.0, basket_nav[1:] / basket_nav[:-1] - 1.0]
        basket_active = np.any(np.stack(position_active), axis=0)
        rows.append({"signal_date": date, "entry_date": dates[next_t], "exit_date": dates[exit_t],
                     "theme": theme, "probability": probability, "stock_count": len(selected_codes),
                     "candidate_count": len(candidate_idx),
                     "entry_unfilled_count": len(candidate_idx) - len(selected_codes),
                     "candidate_codes": "+".join(candidate_codes),
                     "codes": "+".join(selected_codes), "return": float(basket_nav[-1] - 1.0),
                     "stop_loss": args.stop_loss,
                     "market_momentum_20": float(market_momentum_20[t]),
                     "market_breadth_20": float(market_breadth_20[t]),
                     "theme_momentum_5": float(theme_momentum_5[t, theme_idx]),
                     "theme_breadth_20": float(theme_breadth_20[t, theme_idx])})
        trade_paths.append((basket_daily, basket_active))
        pending_outcomes.setdefault(exit_t, []).append(float(basket_nav[-1] - 1.0))
    trades = pd.DataFrame(rows)
    portfolio_daily = np.zeros(len(dates), dtype=np.float64)
    portfolio_active = np.zeros(len(dates), dtype=bool)
    for row, (path, active) in zip(rows, trade_paths):
        entry_idx = date_index[row["entry_date"]]
        end_idx = entry_idx + len(path)
        active_slice = portfolio_active[entry_idx:end_idx]
        if np.any(active_slice & active):
            raise ValueError("Trade paths overlap; portfolio exposure is not defined")
        portfolio_daily[entry_idx:end_idx] = path
        portfolio_active[entry_idx:end_idx] |= active
    summaries = []
    if not trades.empty:
        date_array = np.asarray(dates)
        trade_year = trades.entry_date.astype(str).str[:4].astype(int)
        segments = {
            "all": (args.start_date, args.end_date,
                    np.ones(len(trades), dtype=bool)),
            "development_2019_2023": ("20190101", "20231231",
                    trade_year.between(2019, 2023).to_numpy()),
            "validation_2024_2025": ("20240101", "20251231",
                    trade_year.between(2024, 2025).to_numpy()),
            "backtest_2026": ("20260101", "20261231",
                    (trade_year == 2026).to_numpy()),
        }
        for segment, (segment_start, segment_end, mask) in segments.items():
            selected = trades.loc[mask].sort_values("entry_date")
            if selected.empty:
                continue
            r = selected["return"].to_numpy(dtype=float)
            start_candidates = np.flatnonzero((date_array >= segment_start) &
                                              (date_array <= args.end_date))
            end_candidates = np.flatnonzero((date_array <= segment_end) &
                                            (date_array >= args.start_date))
            if not len(start_candidates) or not len(end_candidates):
                continue
            start_idx, end_idx = int(start_candidates[0]), int(end_candidates[-1])
            if end_idx < start_idx:
                continue
            daily = portfolio_daily[start_idx:end_idx + 1]
            active = portfolio_active[start_idx:end_idx + 1]
            equity = np.cumprod(1.0 + daily)
            peak = np.maximum.accumulate(np.r_[1.0, equity])
            dd = equity / peak[1:] - 1.0
            years = len(daily) / 252.0
            daily_vol = float(np.std(daily, ddof=0))
            sharpe = float(np.mean(daily) / daily_vol * np.sqrt(252.0)) if daily_vol > 0 else 0.0
            summaries.append({"segment": segment, "trades": len(r),
                              "trading_days": int(len(daily)),
                              "active_trade_days": int(active.sum()),
                              "invested_day_ratio": float(active.mean()),
                              "total_return": float(equity[-1] - 1.0),
                              "annualized_return": float(equity[-1] ** (1.0 / years) - 1.0)
                              if years > 0 and equity[-1] > 0 else -1.0,
                              "max_drawdown_daily": float(dd.min()),
                              "sharpe_daily": sharpe,
                              "win_rate": float(np.mean(r > 0)),
                              "mean_trade_return": float(np.mean(r)),
                              "median_trade_return": float(np.median(r))})
    args.output.mkdir(parents=True, exist_ok=True)
    trades.to_csv(args.output / "basket_trades.csv", index=False, encoding="utf-8-sig")
    equity = np.cumprod(1.0 + portfolio_daily)
    pd.DataFrame({"date": dates, "daily_return": portfolio_daily,
                  "equity": equity, "invested": portfolio_active}).to_csv(
        args.output / "daily_equity.csv", index=False, encoding="utf-8-sig")
    result = {"configuration": {"stock_method": ("external_lambdarank"
                                                    if args.stock_score_file else args.stock_method),
                                 "stock_count": args.stock_count, "stop_loss": args.stop_loss,
                                 "stock_score_file": str(args.stock_score_file) if args.stock_score_file else None,
                                 "weighting": args.weighting,
                                 "probability_floor": args.probability_floor,
                                 "probability_quantile": args.probability_quantile,
                                 "market_momentum_floor": args.market_momentum_floor,
                                 "market_momentum_quantile": args.market_momentum_quantile,
                                 "market_breadth_floor": args.market_breadth_floor,
                                 "theme_momentum_floor": args.theme_momentum_floor,
                                 "theme_breadth_floor": args.theme_breadth_floor,
                                 "loss_cooldown_signals": args.loss_cooldown_signals,
                                 "hold_days": args.hold_days,
                                 "rebalance_every": args.rebalance_every,
                                 "rebalance_schedule": "every Nth full-calendar trading day from start_date; missing signal slots are skipped without shifting cadence",
                                 "future_price_policy": "unexecutable T+1 entries remain at preset weight in cash; invalid holding-period prices fail evaluation instead of dropping/reweighting a stock",
                                 "entry_unfilled_candidates": entry_unfilled_candidates,
                                 "attempted_candidate_slots": attempted_candidate_slots,
                                 "signal": "saved walk-forward ML Top-1 theme",
                                 "daily_price_supplement": str(args.supplement) if args.supplement else None,
                                 "entry": "T+1 open", "prices_loaded": loaded},
              "summary": summaries}
    (args.output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--signal-dir", type=Path, required=True)
    parser.add_argument("--stock-score-file", type=Path, default=None)
    parser.add_argument("--price-dir", type=Path, default=Path(r"D:\tool\dataset\csv_data"))
    parser.add_argument("--mapping", type=Path, default=Path(r"D:\tool\dataset\kpl_all_sector_stocks_details.csv"))
    parser.add_argument("--supplement", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-date", default="20190101")
    parser.add_argument("--end-date", default="20260731")
    parser.add_argument("--stock-method", default="positive_momentum_low_vol")
    parser.add_argument("--stock-count", type=int, default=3)
    parser.add_argument("--weighting", choices=("equal", "inverse_vol"), default="equal")
    parser.add_argument("--stop-loss", type=float, default=0.08)
    parser.add_argument("--probability-floor", type=float, default=0.0)
    parser.add_argument("--probability-quantile", type=float, default=-1.0)
    parser.add_argument("--market-momentum-floor", type=float, default=-1.0)
    parser.add_argument("--market-momentum-quantile", type=float, default=-1.0)
    parser.add_argument("--market-breadth-floor", type=float, default=-1.0)
    parser.add_argument("--theme-momentum-floor", type=float, default=-1.0)
    parser.add_argument("--theme-breadth-floor", type=float, default=-1.0)
    parser.add_argument("--loss-cooldown-signals", type=int, default=0)
    parser.add_argument("--hold-days", type=int, default=5)
    parser.add_argument("--rebalance-every", type=int, default=5)
    parser.add_argument("--commission", type=float, default=0.0003)
    parser.add_argument("--transfer", type=float, default=0.00001)
    parser.add_argument("--stamp-tax", type=float, default=0.0005)
    print(json.dumps(evaluate(parser.parse_args()), ensure_ascii=False, indent=2))
