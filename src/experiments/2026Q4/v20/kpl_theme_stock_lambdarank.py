"""Walk-forward stock ranking inside a point-in-time Top-1 KPL theme."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from kpl_theme_ml_walkforward import (
    cross_sectional_rank_target,
    load_inputs,
    matured_train_days,
    mean_daily_rank_ic,
    ranking_group_sizes,
    rolling_mean,
    rolling_std,
    rolling_sum,
)
from sklearn.metrics import average_precision_score, roc_auc_score


STOCK_FEATURE_NAMES = (
    "ret_1", "ret_5", "ret_20", "ret_60_skip5", "ret_120",
    "vol_20", "relative_ret_20", "proximity_high_20", "log_amount_20",
)


def _forward_log_returns(daily_returns: np.ndarray, horizon: int) -> np.ndarray:
    log_returns = np.log1p(np.clip(daily_returns, -0.95, None))
    log_returns[~np.isfinite(daily_returns)] = np.nan
    trailing = rolling_sum(log_returns, horizon)
    future = np.roll(trailing, -horizon, axis=0)
    future[-horizon:, ...] = np.nan
    return future


def forward_execution_log_returns(open_: np.ndarray, close: np.ndarray,
                                  stock_returns: np.ndarray,
                                  horizon: int) -> np.ndarray:
    """Return log(open[T+1] -> close[T+horizon]) with executable-bar checks."""
    if open_.shape != close.shape or close.shape != stock_returns.shape:
        raise ValueError("open, close, and stock_returns must have matching shapes")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    n_dates, n_stocks = close.shape
    result = np.full_like(close, np.nan, dtype=np.float32)
    for signal_day in range(0, max(0, n_dates - horizon)):
        entry_day = signal_day + 1
        exit_day = signal_day + horizon
        entry = open_[entry_day]
        previous_close = close[signal_day]
        exit_close = close[exit_day]
        valid = (np.isfinite(entry) & np.isfinite(previous_close) &
                 np.isfinite(exit_close) & (entry > 0) &
                 (previous_close > 0) & (exit_close > 0))
        # Match the execution evaluator's discontinuity rejection. The entry
        # gap and every subsequent close-to-close bar must be usable.
        valid &= np.abs(entry / np.where(valid, previous_close, 1.0) - 1.0) <= 0.35
        for day in range(entry_day + 1, exit_day + 1):
            valid &= np.isfinite(stock_returns[day])
        with np.errstate(divide="ignore", invalid="ignore"):
            result[signal_day] = np.where(
                valid, np.log(exit_close / np.where(valid, entry, 1.0)), np.nan)
    return result


def forward_execution_market_log_returns(open_: np.ndarray, close: np.ndarray,
                                         stock_returns: np.ndarray,
                                         horizon: int) -> np.ndarray:
    """Market-average counterpart to forward_execution_log_returns."""
    if open_.shape != close.shape or close.shape != stock_returns.shape:
        raise ValueError("open, close, and stock_returns must have matching shapes")
    valid_open = np.isfinite(open_) & np.isfinite(close) & (open_ > 0) & (close > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        entry_returns = np.where(valid_open, close / open_ - 1.0, np.nan)
    entry_mean = np.nanmean(entry_returns, axis=1)
    close_valid = np.isfinite(stock_returns)
    close_count = close_valid.sum(axis=1)
    close_mean = np.divide(
        np.nansum(stock_returns, axis=1), close_count,
        out=np.full(len(close), np.nan, dtype=np.float32), where=close_count > 0)
    result = np.full(len(close), np.nan, dtype=np.float32)
    for signal_day in range(0, max(0, len(close) - horizon)):
        entry_day = signal_day + 1
        exit_day = signal_day + horizon
        daily = np.r_[entry_mean[entry_day], close_mean[entry_day + 1:exit_day + 1]]
        if len(daily) != horizon or not np.all(np.isfinite(daily)):
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            result[signal_day] = np.log1p(np.clip(daily, -0.95, None)).sum()
    return result


def clean_stock_returns(close: np.ndarray) -> np.ndarray:
    returns = np.full_like(close, np.nan, dtype=np.float32)
    previous, current = close[:-1], close[1:]
    valid = np.isfinite(previous) & np.isfinite(current) & (previous > 0) & (current > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = current / np.where(valid, previous, 1.0) - 1.0
    valid &= np.isfinite(raw) & (np.abs(raw) <= 0.35)
    returns[1:] = np.where(valid, raw, np.nan)
    return returns


def build_stock_panel(stock_returns: np.ndarray, close: np.ndarray,
                      amount: np.ndarray, horizon: int, open_: np.ndarray | None = None,
                      execution_aligned: bool = False):
    """Create causal stock features and a daily cross-sectional forward-return rank."""
    if stock_returns.shape != close.shape or amount.shape != close.shape:
        raise ValueError("returns, close, and amount arrays must have the same shape")
    n_dates, n_stocks = close.shape
    log_returns = np.log1p(np.clip(stock_returns, -0.95, None))
    log_returns[~np.isfinite(stock_returns)] = np.nan
    ret5 = np.expm1(rolling_sum(log_returns, 5))
    ret20 = np.expm1(rolling_sum(log_returns, 20))
    ret60 = np.expm1(rolling_sum(log_returns, 60))
    ret120 = np.expm1(rolling_sum(log_returns, 120))
    ret60_skip5 = np.full_like(ret60, np.nan)
    ret60_skip5[5:] = ret60[:-5]

    market_valid = np.isfinite(stock_returns)
    market_count = market_valid.sum(axis=1)
    market_mean = np.divide(
        np.nansum(stock_returns, axis=1), market_count,
        out=np.full(n_dates, np.nan, dtype=np.float32), where=market_count > 0)
    market_log = np.log1p(np.clip(market_mean, -0.95, None))
    market_log[~np.isfinite(market_log)] = np.nan
    market20 = rolling_sum(market_log[:, None], 20)[:, 0]
    relative20 = ret20 - np.expm1(market20[:, None])

    close_frame = pd.DataFrame(close)
    high20 = close_frame.rolling(20, min_periods=20).max().to_numpy(dtype=np.float32)
    proximity20 = close / high20 - 1.0

    amount_valid = np.isfinite(amount) & (amount >= 0)
    log_amount = np.log1p(np.where(amount_valid, amount, np.nan)).astype(np.float32)
    amount20 = rolling_mean(log_amount, 20)

    features = np.stack([
        stock_returns, ret5, ret20, ret60_skip5, ret120,
        rolling_std(stock_returns, 20), relative20, proximity20, amount20,
    ], axis=2).astype(np.float32)

    return_coverage20 = rolling_sum(np.isfinite(stock_returns).astype(np.float32), 20)
    amount_coverage20 = rolling_sum(amount_valid.astype(np.float32), 20)
    feature_valid = ((return_coverage20 >= 18) & (amount_coverage20 >= 10) &
                     np.isfinite(close) & (close > 0))

    if execution_aligned:
        if open_ is None:
            raise ValueError("open prices are required for execution-aligned labels")
        future_stock = forward_execution_log_returns(open_, close, stock_returns, horizon)
        market_future = forward_execution_market_log_returns(
            open_, close, stock_returns, horizon)
    else:
        future_stock = _forward_log_returns(stock_returns, horizon)
        market_future = _forward_log_returns(market_mean[:, None], horizon)[:, 0]
    future_excess = future_stock - market_future[:, None]
    label_valid = np.isfinite(future_excess) & feature_valid
    targets = cross_sectional_rank_target(future_excess, label_valid)
    del log_returns, ret5, ret20, ret60, ret60_skip5, ret120, relative20
    del close_frame, high20, proximity20, amount_valid, log_amount, amount20
    return features, feature_valid, targets, label_valid, future_excess


def make_stock_binary_targets(future_excess: np.ndarray, label_valid: np.ndarray,
                              threshold: float = 0.0) -> np.ndarray:
    """Point-in-time-safe binary outcome labels, NaN where future is immature."""
    if future_excess.shape != label_valid.shape:
        raise ValueError("future_excess and label_valid must have matching shapes")
    target = np.full(future_excess.shape, np.nan, dtype=np.float32)
    valid = label_valid & np.isfinite(future_excess)
    target[valid] = (future_excess[valid] > threshold).astype(np.float32)
    return target


def binary_ranking_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    valid = np.isfinite(labels) & np.isfinite(scores)
    y, p = labels[valid], scores[valid]
    if not len(y):
        return {"rows": 0, "positive_rate": None, "auc": None,
                "average_precision": None, "precision_at_1": None}
    order = np.argsort(p)[::-1]
    return {
        "rows": int(len(y)), "positive_rate": float(y.mean()),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None,
        "average_precision": float(average_precision_score(y, p)),
        "precision_at_1": float(y[order[0]]),
    }


def theme_stock_score_rows(dates, themes, stocks, membership: csr_matrix,
                           stock_scores: np.ndarray, signal_map: dict[str, tuple[str, float]],
                           date_index: dict[str, int]):
    rows = []
    top_rows = []
    theme_index = {name: i for i, name in enumerate(themes)}
    for date, (theme, theme_score) in signal_map.items():
        t = date_index.get(date)
        theme_idx = theme_index.get(theme)
        if t is None or theme_idx is None:
            continue
        members = membership.getrow(theme_idx).indices
        valid = np.isfinite(stock_scores[t, members])
        members = members[valid]
        scores = stock_scores[t, members]
        if not len(members):
            continue
        rows.extend({"date": date, "theme": theme, "code": stocks[j],
                     "theme_score": theme_score, "score": float(score)}
                    for j, score in zip(members, scores))
        top = int(np.argmax(scores))
        top_rows.append({"date": date, "theme": theme, "theme_score": theme_score,
                         "code": stocks[int(members[top])], "stock_score": float(scores[top])})
    return rows, top_rows


def usable_theme_signal_map(theme_signal: pd.DataFrame) -> dict[str, tuple[str, float]]:
    """Return only actionable dated theme signals; discard gated/empty rows."""
    usable = theme_signal.dropna(subset=["theme", "probability"])
    usable = usable[usable["theme"].astype(str).str.strip().ne("")]
    usable = usable.copy()
    usable["date"] = usable["date"].astype(str).str.zfill(8)
    usable["probability"] = pd.to_numeric(usable["probability"], errors="coerce")
    usable = usable.dropna(subset=["probability"])
    return {row.date: (str(row.theme), float(row.probability))
            for row in usable.itertuples()}


def main(args):
    dates, themes, stocks, _, membership, prices, loaded = load_inputs(
        args.price_dir, args.mapping, args.supplement)
    stock_returns = clean_stock_returns(prices["close"])
    execution_aligned = args.target.endswith("_execution")
    base_target = args.target.removesuffix("_execution")
    features, feature_valid, targets, label_valid, future_excess = build_stock_panel(
        stock_returns, prices["close"], prices["amount"], args.horizon,
        open_=prices["open"], execution_aligned=execution_aligned)
    binary_targets = make_stock_binary_targets(future_excess, label_valid)
    absolute_forward = (forward_execution_log_returns(
        prices["open"], prices["close"], stock_returns, args.horizon)
        if execution_aligned else _forward_log_returns(stock_returns, args.horizon))
    absolute_targets = make_stock_binary_targets(absolute_forward, label_valid)
    model_target = (targets if base_target == "rank" else
                    binary_targets if base_target == "positive_excess" else absolute_targets)
    n_dates, n_stocks, n_features = features.shape
    flat_x = features.reshape(-1, n_features)
    flat_y = model_target.reshape(-1)
    flat_feature_valid = feature_valid.reshape(-1)
    flat_label_valid = label_valid.reshape(-1)
    date_years = np.asarray([int(date[:4]) for date in dates])
    stock_pred = np.full((n_dates, n_stocks), np.nan, dtype=np.float32)
    theme_signal = pd.read_csv(args.theme_signal_dir / "daily_ml_top_theme.csv",
                               dtype={"date": str, "theme": str})
    theme_signal["date"] = theme_signal["date"].str.zfill(8)
    signal_map = usable_theme_signal_map(theme_signal)
    date_index = {date: i for i, date in enumerate(dates)}
    folds = []

    for year in range(args.test_start_year, args.test_end_year + 1):
        test_days = np.flatnonzero(date_years == year)
        if not len(test_days):
            continue
        train_days = matured_train_days(int(test_days[0]), args.horizon)
        train_days = train_days[train_days % args.train_stride == 0]
        train_flat_idx = (train_days[:, None] * n_stocks +
                          np.arange(n_stocks, dtype=np.int32)[None, :]).ravel()
        train_mask = (flat_feature_valid[train_flat_idx] & flat_label_valid[train_flat_idx] &
                      np.isfinite(flat_y[train_flat_idx]))
        train_idx = train_flat_idx[train_mask]
        groups = ranking_group_sizes(train_idx, n_stocks)
        if len(train_idx) < args.min_train_rows or (base_target == "rank" and not len(groups)):
            folds.append({"year": year, "status": "insufficient_training",
                          "train_rows": int(len(train_idx)), "train_groups": int(len(groups))})
            continue

        if base_target == "rank":
            from lightgbm import LGBMRanker
            model = LGBMRanker(
                objective="lambdarank", label_gain=[0, 1, 3, 7, 15],
                n_estimators=args.max_iter, learning_rate=0.04,
                num_leaves=15, max_depth=-1, min_child_samples=100,
                reg_lambda=5.0, reg_alpha=0.1, colsample_bytree=0.9,
                subsample=0.85, subsample_freq=1, max_bin=63,
                random_state=42, n_jobs=-1, verbosity=-1,
            )
            relevance = np.minimum(4, np.floor(flat_y[train_idx] * 5)).astype(np.int32)
            model.fit(flat_x[train_idx], relevance, group=groups)
        else:
            from lightgbm import LGBMClassifier
            model = LGBMClassifier(
                objective="binary", n_estimators=args.max_iter, learning_rate=0.04,
                num_leaves=15, max_depth=-1, min_child_samples=100,
                reg_lambda=5.0, reg_alpha=0.1, colsample_bytree=0.9,
                subsample=0.85, subsample_freq=1, max_bin=63,
                random_state=42, n_jobs=-1, verbosity=-1,
            )
            model.fit(flat_x[train_idx], flat_y[train_idx].astype(np.int32))

        test_flat_idx = (test_days[:, None] * n_stocks +
                         np.arange(n_stocks, dtype=np.int32)[None, :]).ravel()
        test_mask = flat_feature_valid[test_flat_idx]
        test_idx = test_flat_idx[test_mask]
        if len(test_idx):
            predictions = (model.booster_.predict(flat_x[test_idx]) if base_target == "rank"
                           else model.predict_proba(flat_x[test_idx])[:, 1])
            stock_pred.ravel()[test_idx] = predictions.astype(np.float32)

        selected_rows = []
        selected_theme_mask = np.zeros((len(test_days), n_stocks), dtype=bool)
        theme_idx_map = {name: i for i, name in enumerate(themes)}
        for day in test_days:
            date = dates[day]
            signal = signal_map.get(date)
            if signal is None:
                continue
            theme_idx = theme_idx_map.get(signal[0])
            if theme_idx is None:
                continue
            members = membership.getrow(theme_idx).indices
            # OOS score availability is independent of whether the future
            # outcome has matured; use labels only for evaluation below.
            valid = np.isfinite(stock_pred[day, members])
            members = members[valid]
            if len(members) < 2:
                continue
            selected_rows.extend((day, int(stock_idx)) for stock_idx in members)
            selected_theme_mask[day - int(test_days[0]), members] = True

        fold = {"year": year, "status": "ok", "train_rows": int(len(train_idx)),
                "train_groups": int(len(groups)), "test_scored_rows": int(len(test_idx)),
                "matured_selected_theme_rows": int(len(selected_rows)),
                "market_mean_daily_rank_ic": mean_daily_rank_ic(
                    stock_pred[test_days], targets[test_days], label_valid[test_days])}
        fold["selected_theme_binary_metrics"] = binary_ranking_metrics(
            (absolute_targets if base_target == "positive_absolute" else binary_targets)[test_days],
            np.where(selected_theme_mask, stock_pred[test_days], np.nan))
        if selected_rows:
            fold["selected_theme_mean_daily_rank_ic"] = mean_daily_rank_ic(
                stock_pred[test_days], targets[test_days],
                label_valid[test_days] & selected_theme_mask)
            selected_theme_top_returns = []
            for day in test_days:
                signal = signal_map.get(dates[day])
                if signal is None:
                    continue
                theme_idx = theme_idx_map.get(signal[0])
                if theme_idx is None:
                    continue
                members = membership.getrow(theme_idx).indices
                valid = np.isfinite(stock_pred[day, members]) & label_valid[day, members]
                members = members[valid]
                if len(members):
                    chosen = members[int(np.argmax(stock_pred[day, members]))]
                    selected_theme_top_returns.append(
                        float(future_excess[day, chosen]))
            fold["selected_theme_top1_mean_future_excess"] = (
                float(np.mean(selected_theme_top_returns)) if selected_theme_top_returns else None)
        folds.append(fold)
        print(f"stock ranker {year}: fitted {len(train_idx):,} rows across {len(groups):,} dates; "
              f"scored {len(test_idx):,} stock-days", flush=True)

    score_rows, top_rows = theme_stock_score_rows(
        dates, themes, stocks, membership, stock_pred, signal_map, date_index)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(score_rows, columns=("date", "theme", "code", "theme_score", "score")).to_csv(
        args.output / "stock_oos_scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(top_rows).to_csv(args.output / "daily_stock_top_picks.csv", index=False,
                                  encoding="utf-8-sig")
    pd.DataFrame(folds).to_csv(args.output / "walk_forward_folds.csv", index=False,
                               encoding="utf-8-sig")
    summary = {
        "model": "LightGBM LambdaRank" if base_target == "rank" else "LightGBM binary classifier",
        "target": (f"daily cross-sectional rank of next-{args.horizon}-session stock log-return excess over mapped-universe market average"
                   if base_target == "rank" else
                   f"next-{args.horizon}-session {'positive absolute return' if base_target == 'positive_absolute' else 'positive market-excess return'}"),
        "execution_aligned_labels": execution_aligned,
        "features": STOCK_FEATURE_NAMES,
        "test_start_year": args.test_start_year,
        "test_end_year": args.test_end_year,
        "training_date_stride": args.train_stride,
        "training_label_purge_sessions": args.horizon,
        "signal_theme_source": str(args.theme_signal_dir),
        "daily_price_supplement": str(args.supplement) if args.supplement else None,
        "prices_loaded": loaded,
        "static_membership_assumption": "current KPL membership treated as fixed historically",
        "walk_forward_folds": folds,
        "scored_selected_theme_stock_rows": len(score_rows),
        "limitations": ["Daily bars cannot reproduce price-limit queueing, auction liquidity, or exact intraday stop fills.",
                        "Stock labels are cross-sectional market-excess return ranks, not calibrated expected returns."]
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"folds": folds, "scored_selected_theme_stock_rows": len(score_rows)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--price-dir", type=Path, default=Path(r"D:\tool\dataset\csv_data"))
    parser.add_argument("--mapping", type=Path,
                        default=Path(r"D:\tool\dataset\kpl_all_sector_stocks_details.csv"))
    parser.add_argument("--supplement", type=Path, default=None)
    parser.add_argument("--theme-signal-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-start-year", type=int, default=2019)
    parser.add_argument("--test-end-year", type=int, default=2026)
    parser.add_argument("--horizon", type=int, choices=(5, 10, 20), default=5)
    parser.add_argument("--train-stride", type=int, default=5)
    parser.add_argument("--min-train-rows", type=int, default=10_000)
    parser.add_argument("--max-iter", type=int, default=80)
    parser.add_argument("--target", choices=("rank", "rank_execution",
                                              "positive_excess", "positive_absolute",
                                              "positive_excess_execution",
                                              "positive_absolute_execution"),
                        default="rank")
    main(parser.parse_args())
