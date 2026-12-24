"""Rolling ML research: fixed KPL membership -> persistent theme -> stock.

All predictors are computed from information available through the signal-day
close. Each test year is predicted by a model fitted only to earlier, fully
matured labels. Theme-persistence history features are delayed until their
complete label horizon has elapsed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


PRICE_COLUMNS = ("open", "high", "low", "close", "amount")
HORIZON = 10
FEATURE_NAMES = [
    "ret_1", "ret_3", "ret_5", "ret_10", "ret_20", "ret_60",
    "excess_5", "excess_20", "breadth_1", "breadth_5", "breadth_10",
    "breadth_20", "strong_breadth_5", "strong_breadth_20",
    "vol_5", "vol_20", "dispersion_5", "dispersion_20",
    "breadth_accel", "ret_accel", "log_amount_5", "log_amount_20",
    "amount_accel", "theme_size", "coverage", "market_ret_20",
    "market_breadth_20", "rank_ret_5", "rank_ret_20", "rank_breadth_20",
    "rank_amount_5", "ret_2", "ret_8", "ret_15", "ret_40", "ret_120",
    "ret_250", "excess_60", "breadth_3", "breadth_60",
    "limit_breadth_5", "limit_breadth_20", "down_breadth_5",
    "down_breadth_20", "daily_positive_rate_5", "daily_positive_rate_20",
    "trend_efficiency_20", "drawdown_20", "return_vol_adjusted_20",
    "gap_return_5", "gap_return_20", "intraday_return_5",
    "intraday_return_20", "high_low_range_5", "high_low_range_20",
    "close_location_5", "close_location_20", "amount_rel_5_60",
    "market_ret_5", "market_ret_60", "market_breadth_5",
    "market_breadth_60", "market_vol_20", "rank_ret_10", "rank_ret_60",
    "rank_excess_20", "rank_breadth_5", "rank_limit_breadth_5",
    "rank_down_breadth_5", "rank_vol_20", "matured_label_rate_21",
    "matured_label_rate_63", "matured_label_rate_126",
    "matured_label_rate_252", "matured_positive_return_rate_63",
    "matured_broad_rate_63", "matured_forward_return_mean_63",
    "matured_forward_breadth_mean_63",
]
CORE_FEATURES = FEATURE_NAMES[:31]
MARKET_REGIME_FEATURES = [
    "market_ret_5", "market_ret_60", "market_breadth_5",
    "market_breadth_60", "market_vol_20",
]
MATURED_HISTORY_FEATURES = [
    "matured_label_rate_21", "matured_label_rate_63",
    "matured_label_rate_126", "matured_label_rate_252",
    "matured_positive_return_rate_63", "matured_broad_rate_63",
    "matured_forward_return_mean_63", "matured_forward_breadth_mean_63",
]
FEATURE_PROFILES = {
    "core": CORE_FEATURES,
    "market": CORE_FEATURES + MARKET_REGIME_FEATURES,
    "history": CORE_FEATURES + MATURED_HISTORY_FEATURES,
    "market_history": CORE_FEATURES + MARKET_REGIME_FEATURES + MATURED_HISTORY_FEATURES,
    "expanded": FEATURE_NAMES,
}


def feature_names_for_profile(profile: str) -> list[str]:
    try:
        return list(FEATURE_PROFILES[profile])
    except KeyError as exc:
        raise ValueError(f"unknown feature profile: {profile}") from exc


def code6(value: object) -> str:
    return str(value).split(".")[0].strip().zfill(6)


def calendar_gaps(dates: np.ndarray, max_gap_days: int = 14):
    parsed = pd.to_datetime(dates, format="%Y%m%d")
    day_diffs = parsed.to_series().diff().dt.days.to_numpy()
    return [(str(dates[i - 1]), str(dates[i]), int(day_diffs[i]))
            for i in np.flatnonzero(day_diffs > max_gap_days)]


def rolling_sum(values: np.ndarray, window: int) -> np.ndarray:
    return pd.DataFrame(values).rolling(window, min_periods=window).sum().to_numpy(dtype=np.float32)


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    return pd.DataFrame(values).rolling(window, min_periods=window).mean().to_numpy(dtype=np.float32)


def rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    return pd.DataFrame(values).rolling(window, min_periods=window).std(ddof=0).to_numpy(dtype=np.float32)


def matured_rolling_mean(values: np.ndarray, valid: np.ndarray, window: int,
                         horizon: int, min_fraction: float = 0.5) -> np.ndarray:
    """Rolling historical outcome mean, using only labels fully known before today."""
    values = np.asarray(values, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if values.shape != valid.shape or values.ndim != 2:
        raise ValueError("historical outcome values and validity must be matching 2D arrays")
    if window < 1 or horizon < 0 or not 0.0 < min_fraction <= 1.0:
        raise ValueError("invalid historical outcome window, horizon, or min_fraction")
    min_periods = max(1, int(math.ceil(window * min_fraction)))
    # A label at s covers s+1..s+horizon and is known at the close of
    # s+horizon; at signal close t, shift by horizon to include only outcomes
    # whose complete window has already ended.
    delayed = pd.DataFrame(np.where(valid & np.isfinite(values), values, np.nan)).shift(horizon)
    return delayed.rolling(window, min_periods=min_periods).mean().to_numpy(dtype=np.float32)


def rank_rows(values: np.ndarray) -> np.ndarray:
    return pd.DataFrame(values).rank(axis=1, pct=True).to_numpy(dtype=np.float32)


def cross_sectional_rank_target(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Rank each date's matured forward outcomes; higher future outcome ranks higher."""
    if values.shape != valid.shape:
        raise ValueError("rank target values and validity mask must have the same shape")
    target = np.full(values.shape, np.nan, dtype=np.float32)
    for day in range(values.shape[0]):
        mask = valid[day] & np.isfinite(values[day])
        count = int(mask.sum())
        if count < 2:
            continue
        ranks = rankdata(values[day, mask], method="average")
        target[day, mask] = ((ranks - 1.0) / (count - 1.0)).astype(np.float32)
    return target


def matured_train_days(first_test_day: int, horizon: int,
                       lookback_sessions: int = 0) -> np.ndarray:
    """Matured signal indices before the test fold, optionally bounded in history."""
    if first_test_day < 0 or horizon < 0 or lookback_sessions < 0:
        raise ValueError("test index, horizon, and lookback must be non-negative")
    end = max(0, first_test_day - horizon)
    start = (max(0, first_test_day - lookback_sessions)
             if lookback_sessions > 0 else 0)
    return np.arange(min(start, end), end, dtype=np.int32)


def ranking_group_sizes(flat_indices: np.ndarray, n_themes: int) -> np.ndarray:
    """Number of valid theme rows per date, for date-grouped ranking models."""
    if n_themes < 1:
        raise ValueError("n_themes must be positive")
    if not len(flat_indices):
        return np.asarray([], dtype=np.int32)
    day_ids = np.asarray(flat_indices, dtype=np.int64) // n_themes
    _, counts = np.unique(day_ids, return_counts=True)
    return counts.astype(np.int32)


def make_sustainability_labels(future_ret: np.ndarray, future_market: np.ndarray,
                               future_breadth: np.ndarray, breadth_floor: float = 0.52,
                               require_market_outperformance: bool = True) -> np.ndarray:
    """Build a positive-and-broad theme continuation target.

    Market outperformance is optional: it is useful for a relative-strength
    task, but not required when the research question is simply whether the
    theme continues rising with broad member participation.
    """
    if future_ret.shape != future_breadth.shape or future_ret.ndim != 2:
        raise ValueError("future return and breadth must be matching 2D arrays")
    if future_market.shape != (future_ret.shape[0],):
        raise ValueError("future market return must have one value per date")
    positive_and_broad = (future_ret > 0.0) & (future_breadth > breadth_floor)
    if require_market_outperformance:
        positive_and_broad &= future_ret > future_market[:, None]
    return positive_and_broad.astype(np.float32)


def combine_sustainability_component_scores(positive_return_probability: np.ndarray,
                                           broad_participation_probability: np.ndarray
                                           ) -> np.ndarray:
    """Combine independently predicted return and breadth probabilities.

    The product is a ranking score under a conditional-independence
    approximation; it is not a calibrated probability of the joint event.
    """
    positive_return_probability = np.asarray(positive_return_probability, dtype=np.float32)
    broad_participation_probability = np.asarray(broad_participation_probability, dtype=np.float32)
    if positive_return_probability.shape != broad_participation_probability.shape:
        raise ValueError("component probability arrays must have matching shapes")
    valid = (np.isfinite(positive_return_probability) &
             np.isfinite(broad_participation_probability) &
             (positive_return_probability >= 0.0) & (positive_return_probability <= 1.0) &
             (broad_participation_probability >= 0.0) &
             (broad_participation_probability <= 1.0))
    combined = np.full(positive_return_probability.shape, np.nan, dtype=np.float32)
    combined[valid] = (positive_return_probability[valid] *
                       broad_participation_probability[valid])
    return combined


def mean_daily_rank_ic(predictions: np.ndarray, targets: np.ndarray,
                       valid: np.ndarray) -> float | None:
    daily_ics = []
    for day in range(predictions.shape[0]):
        mask = valid[day] & np.isfinite(predictions[day]) & np.isfinite(targets[day])
        if int(mask.sum()) < 2 or len(np.unique(predictions[day, mask])) < 2 or \
                len(np.unique(targets[day, mask])) < 2:
            continue
        ic = spearmanr(predictions[day, mask], targets[day, mask]).statistic
        if np.isfinite(ic):
            daily_ics.append(float(ic))
    return float(np.mean(daily_ics)) if daily_ics else None


def mean_daily_auc(predictions: np.ndarray, labels: np.ndarray,
                   valid: np.ndarray) -> float | None:
    daily_aucs = []
    for day in range(predictions.shape[0]):
        mask = valid[day] & np.isfinite(predictions[day]) & np.isfinite(labels[day])
        if int(mask.sum()) < 2 or len(np.unique(labels[day, mask])) < 2:
            continue
        daily_aucs.append(float(roc_auc_score(labels[day, mask], predictions[day, mask])))
    return float(np.mean(daily_aucs)) if daily_aucs else None


def top1_forward_mean(predictions: np.ndarray, forward_returns: np.ndarray,
                      valid: np.ndarray) -> float | None:
    selected_returns = []
    for day in range(predictions.shape[0]):
        mask = valid[day] & np.isfinite(predictions[day]) & np.isfinite(forward_returns[day])
        if not mask.any():
            continue
        candidates = np.flatnonzero(mask)
        chosen = candidates[int(np.argmax(predictions[day, mask]))]
        selected_returns.append(float(forward_returns[day, chosen]))
    return float(np.mean(selected_returns)) if selected_returns else None


def rolling_past_quantile(values: np.ndarray, window: int = 252,
                          quantile: float = 0.90,
                          min_history: int = 126) -> np.ndarray:
    """Return a score gate using only earlier observations, never the current row."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("rolling score values must be one-dimensional")
    if window < 1 or min_history < 1 or min_history > window:
        raise ValueError("require 1 <= min_history <= window")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between 0 and 1")
    thresholds = np.full(len(values), np.nan, dtype=np.float64)
    for i in range(len(values)):
        history = values[max(0, i - window):i]
        history = history[np.isfinite(history)]
        if len(history) >= min_history:
            thresholds[i] = np.quantile(history, quantile)
    return thresholds.astype(np.float32)


def precision_gate_metrics(labels: np.ndarray, scores: np.ndarray,
                           thresholds: np.ndarray, valid: np.ndarray) -> dict:
    """Summarize selective daily Top-1 precision and signal/recall coverage."""
    eligible = valid & np.isfinite(labels) & np.isfinite(scores)
    selected = eligible & np.isfinite(thresholds) & (scores >= thresholds)
    positives = eligible & (labels > 0)
    selected_count = int(selected.sum())
    eligible_count = int(eligible.sum())
    positive_count = int(positives.sum())
    return {
        "eligible_days": eligible_count,
        "selected_days": selected_count,
        "coverage": float(selected_count / eligible_count) if eligible_count else None,
        "precision": float(np.mean(labels[selected])) if selected_count else None,
        "recall": (float(np.sum(labels[selected] > 0) / positive_count)
                   if positive_count else None),
        "baseline_top1_precision": (float(np.mean(labels[eligible]))
                                    if eligible_count else None),
    }


def fixed_development_quantile_sweep(labels: np.ndarray, scores: np.ndarray,
                                     years: np.ndarray, development_end_year: int = 2023,
                                     quantiles: tuple[float, ...] = (0.90, 0.95, 0.975, 0.99)
                                     ) -> list[dict]:
    """Evaluate fixed score cutoffs learned only from development OOS rows."""
    labels = np.asarray(labels, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float64)
    years = np.asarray(years, dtype=np.int32)
    if labels.ndim != 1 or scores.shape != labels.shape or years.shape != labels.shape:
        raise ValueError("labels, scores, and years must be matching one-dimensional arrays")
    if any(not 0.0 <= quantile <= 1.0 for quantile in quantiles):
        raise ValueError("quantiles must be between 0 and 1")
    valid = np.isfinite(labels) & np.isfinite(scores)
    development = valid & (years <= development_end_year)
    if not development.any():
        return []
    rows = []
    evaluation_segments = [("development", development)]
    evaluation_segments.append(("holdout", valid & (years > development_end_year)))
    evaluation_segments.extend(
        (str(int(year)), valid & (years == year)) for year in np.unique(years[valid]))
    for quantile in quantiles:
        threshold = float(np.quantile(scores[development], quantile))
        for segment, segment_mask in evaluation_segments:
            eligible_count = int(segment_mask.sum())
            if eligible_count == 0:
                continue
            selected = segment_mask & (scores >= threshold)
            selected_count = int(selected.sum())
            positive_count = int(np.sum(labels[segment_mask] > 0))
            selected_positive = int(np.sum(labels[selected] > 0))
            rows.append({
                "development_end_year": int(development_end_year),
                "quantile": float(quantile), "threshold": threshold,
                "segment": segment, "eligible_rows": eligible_count,
                "selected_rows": selected_count,
                "coverage": float(selected_count / eligible_count),
                "precision": (float(np.mean(labels[selected])) if selected_count else None),
                "recall": (float(selected_positive / positive_count) if positive_count else None),
                "baseline_prevalence": float(np.mean(labels[segment_mask])),
            })
    return rows


def load_inputs(price_dir: Path, mapping_path: Path, supplement_path: Path | None = None):
    mapping_df = pd.read_csv(mapping_path, encoding="utf-8-sig", dtype=str)
    required = {"题材名称", "股票代码"}
    if not required.issubset(mapping_df.columns):
        raise ValueError(f"KPL mapping missing columns {required - set(mapping_df.columns)}")
    mapping_df = mapping_df.dropna(subset=["题材名称", "股票代码"])
    mapping_df["股票代码"] = mapping_df["股票代码"].map(code6)
    themes = sorted(mapping_df["题材名称"].unique())
    stocks = sorted(mapping_df["股票代码"].unique())
    theme_index = {name: i for i, name in enumerate(themes)}
    stock_index = {code: i for i, code in enumerate(stocks)}
    edges = mapping_df[["题材名称", "股票代码"]].drop_duplicates()
    membership = csr_matrix(
        (np.ones(len(edges), dtype=np.float32),
         (edges["题材名称"].map(theme_index).to_numpy(),
          edges["股票代码"].map(stock_index).to_numpy())),
        shape=(len(themes), len(stocks)), dtype=np.float32,
    )
    stock_names = {}
    for _, row in mapping_df.drop_duplicates("股票代码").iterrows():
        stock_names[stock_index[row["股票代码"]]] = str(row.get("股票名称", ""))

    # The daily price files are the source of the full trading calendar.
    calendar_path = price_dir / "000001.csv"
    if not calendar_path.exists():
        raise FileNotFoundError(calendar_path)
    calendar_df = pd.read_csv(calendar_path, usecols=["date"])
    dates = calendar_df["date"].astype(str).str.replace("-", "", regex=False).to_numpy()
    supplement = None
    if supplement_path is not None:
        if not supplement_path.exists():
            raise FileNotFoundError(f"Daily price supplement not found: {supplement_path}")
        supplement = pd.read_csv(supplement_path, encoding="utf-8-sig", dtype={"date": str, "code": str})
        required = {"date", "code", *PRICE_COLUMNS}
        if not required.issubset(supplement.columns):
            raise ValueError(f"Price supplement missing columns: {required - set(supplement.columns)}")
        supplement["date"] = supplement["date"].str.replace("-", "", regex=False).str.zfill(8)
        supplement["code"] = supplement["code"].map(code6)
        if supplement.duplicated(["date", "code"]).any():
            raise ValueError("Price supplement has duplicate date/code rows")
        dates = np.r_[dates, supplement["date"].unique()]
    dates = np.unique(dates)
    large_gaps = calendar_gaps(dates)
    if large_gaps:
        left, right, gap_days = large_gaps[0]
        raise ValueError(
            f"Price calendar has a {gap_days}-day gap between "
            f"{left} and {right}; supply a daily supplement before training."
        )
    date_index = {d: i for i, d in enumerate(dates)}
    shape = (len(dates), len(stocks))
    prices = {key: np.full(shape, np.nan, dtype=np.float32) for key in PRICE_COLUMNS}
    loaded = 0
    for code, j in stock_index.items():
        path = price_dir / f"{code}.csv"
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path)
            if not {"date", *PRICE_COLUMNS}.issubset(df.columns):
                continue
            ds = df["date"].astype(str).str.replace("-", "", regex=False)
            rows = ds.map(date_index)
            keep = rows.notna().to_numpy()
            if not keep.any():
                continue
            row_idx = rows[keep].astype(np.int32).to_numpy()
            factor = (pd.to_numeric(df.loc[keep, "adj_factor"], errors="coerce").to_numpy(dtype=np.float32)
                      if "adj_factor" in df.columns else np.ones(int(keep.sum()), dtype=np.float32))
            factor[~np.isfinite(factor) | (factor <= 0)] = 1.0
            for key in PRICE_COLUMNS:
                arr = pd.to_numeric(df.loc[keep, key], errors="coerce").to_numpy(dtype=np.float32)
                prices[key][row_idx, j] = arr * factor
            loaded += 1
        except Exception:
            continue
    if supplement is not None:
        supplement = supplement[supplement["code"].isin(stock_index)].copy()
        row_idx = supplement["date"].map(date_index).to_numpy(dtype=np.int32)
        col_idx = supplement["code"].map(stock_index).to_numpy(dtype=np.int32)
        for key in PRICE_COLUMNS:
            values = pd.to_numeric(supplement[key], errors="coerce").to_numpy(dtype=np.float32)
            prices[key][row_idx, col_idx] = values
    return dates, themes, stocks, stock_names, membership, prices, loaded


def aggregate_panel(dates, themes, stocks, membership, prices,
                    require_market_outperformance: bool = True):
    close = prices["close"]
    stock_returns = np.full_like(close, np.nan)
    prev, cur = close[:-1], close[1:]
    valid = np.isfinite(prev) & np.isfinite(cur) & (prev > 0) & (cur > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_returns = cur / np.where(valid, prev, 1.0) - 1.0
    # Larger close-to-close moves are impossible for listed A-share boards in
    # one regular session and usually indicate a bad source adjustment row.
    valid &= np.isfinite(raw_returns) & (np.abs(raw_returns) <= 0.35)
    stock_returns[1:] = np.where(valid, raw_returns, np.nan)

    def aggregate(x: np.ndarray) -> np.ndarray:
        return np.asarray((membership @ np.nan_to_num(x, nan=0.0).T).T, dtype=np.float32)

    valid_ret = np.isfinite(stock_returns).astype(np.float32)
    counts = aggregate(valid_ret)
    safe_counts = np.maximum(counts, 1.0)
    mean_ret = aggregate(np.nan_to_num(stock_returns, nan=0.0)) / safe_counts
    mean_sq = aggregate(np.nan_to_num(stock_returns, nan=0.0) ** 2) / safe_counts
    breadth = aggregate((valid_ret * (stock_returns > 0)).astype(np.float32)) / safe_counts
    strong_breadth = aggregate((valid_ret * (stock_returns >= 0.03)).astype(np.float32)) / safe_counts
    limit_breadth = aggregate((valid_ret * (stock_returns >= 0.095)).astype(np.float32)) / safe_counts
    down_breadth = aggregate((valid_ret * (stock_returns <= -0.05)).astype(np.float32)) / safe_counts
    dispersion = np.sqrt(np.maximum(mean_sq - mean_ret ** 2, 0.0))

    amount = prices["amount"]
    amount_valid = np.isfinite(amount) & (amount >= 0)
    log_amount = np.log1p(np.where(amount_valid, amount, 0.0)).astype(np.float32)
    amount_count = np.maximum(aggregate(amount_valid.astype(np.float32)), 1.0)
    theme_log_amount = aggregate(np.where(amount_valid, log_amount, 0.0)) / amount_count

    market_mean = np.nanmean(np.where(valid, stock_returns[1:], np.nan), axis=1)
    market_breadth = np.nanmean(np.where(valid, stock_returns[1:] > 0, np.nan), axis=1)
    market_mean = np.r_[np.nan, market_mean].astype(np.float32)
    market_breadth = np.r_[np.nan, market_breadth].astype(np.float32)
    theme_logret = np.log1p(np.clip(mean_ret, -0.95, None)).astype(np.float32)
    market_logret = np.log1p(np.clip(market_mean, -0.95, None)).astype(np.float32)
    market_logret[~np.isfinite(market_logret)] = np.nan

    ret3 = rolling_sum(theme_logret, 3)
    ret2 = rolling_sum(theme_logret, 2)
    ret5 = rolling_sum(theme_logret, 5)
    ret8 = rolling_sum(theme_logret, 8)
    ret10 = rolling_sum(theme_logret, 10)
    ret15 = rolling_sum(theme_logret, 15)
    ret20 = rolling_sum(theme_logret, 20)
    ret40 = rolling_sum(theme_logret, 40)
    ret60 = rolling_sum(theme_logret, 60)
    ret120 = rolling_sum(theme_logret, 120)
    ret250 = rolling_sum(theme_logret, 250)
    market5 = rolling_sum(market_logret[:, None], 5)[:, 0]
    market20 = rolling_sum(market_logret[:, None], 20)[:, 0]
    market60 = rolling_sum(market_logret[:, None], 60)[:, 0]
    b5, b10, b20 = rolling_mean(breadth, 5), rolling_mean(breadth, 10), rolling_mean(breadth, 20)
    b3, b60 = rolling_mean(breadth, 3), rolling_mean(breadth, 60)
    sb5, sb20 = rolling_mean(strong_breadth, 5), rolling_mean(strong_breadth, 20)
    limit5, limit20 = rolling_mean(limit_breadth, 5), rolling_mean(limit_breadth, 20)
    down5, down20 = rolling_mean(down_breadth, 5), rolling_mean(down_breadth, 20)
    vol5, vol20 = rolling_std(theme_logret, 5), rolling_std(theme_logret, 20)
    disp5, disp20 = rolling_mean(dispersion, 5), rolling_mean(dispersion, 20)
    amt5, amt20 = rolling_mean(theme_log_amount, 5), rolling_mean(theme_log_amount, 20)
    amt60 = rolling_mean(theme_log_amount, 60)
    size = np.log1p(counts)
    coverage = counts / np.maximum(np.asarray(membership.sum(axis=1)).ravel()[None, :], 1.0)

    # Price-action features use only OHLCV available at the signal-day close.
    open_, high, low = prices["open"], prices["high"], prices["low"]
    prev_close = np.full_like(close, np.nan)
    prev_close[1:] = close[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        gap_return = open_ / prev_close - 1.0
        intraday_return = close / open_ - 1.0
        high_low_range = (high - low) / prev_close
        close_location = (close - low) / (high - low)

    def theme_daily_mean(values, mask=None):
        ok = np.isfinite(values)
        if mask is not None:
            ok &= mask
        n = aggregate(ok.astype(np.float32))
        mean = aggregate(np.where(ok, values, 0.0)) / np.maximum(n, 1.0)
        mean[n <= 0] = np.nan
        return mean

    gap_mean = theme_daily_mean(gap_return, np.abs(gap_return) <= 0.35)
    intraday_mean = theme_daily_mean(intraday_return, np.abs(intraday_return) <= 0.35)
    range_mean = theme_daily_mean(high_low_range, (high_low_range >= 0) & (high_low_range <= 0.50))
    location_mean = theme_daily_mean(close_location, (close_location >= 0) & (close_location <= 1))
    gap5, gap20 = rolling_mean(gap_mean, 5), rolling_mean(gap_mean, 20)
    intraday5, intraday20 = rolling_mean(intraday_mean, 5), rolling_mean(intraday_mean, 20)
    range5, range20 = rolling_mean(range_mean, 5), rolling_mean(range_mean, 20)
    location5, location20 = rolling_mean(location_mean, 5), rolling_mean(location_mean, 20)

    # Trend quality: positive-day consistency, return per unit risk and drawdown
    # from the trailing 20-session theme index peak.
    daily_positive_rate20 = rolling_mean((theme_logret > 0).astype(np.float32), 20)
    abs_ret20 = rolling_sum(np.abs(theme_logret), 20)
    trend_efficiency20 = np.abs(ret20) / np.maximum(abs_ret20, 1e-6)
    return_vol_adjusted20 = ret20 / (vol20 * np.sqrt(20.0) + 1e-6)
    theme_level = np.exp(np.cumsum(np.nan_to_num(theme_logret, nan=0.0), axis=0))
    trailing_peak20 = pd.DataFrame(theme_level).rolling(20, min_periods=20).max().to_numpy(dtype=np.float32)
    drawdown20 = theme_level / np.maximum(trailing_peak20, 1e-12) - 1.0

    market_breadth5 = rolling_mean(market_breadth[:, None], 5)[:, 0]
    market_breadth20 = rolling_mean(market_breadth[:, None], 20)[:, 0]
    market_breadth60 = rolling_mean(market_breadth[:, None], 60)[:, 0]
    market_vol20 = rolling_std(market_logret[:, None], 20)[:, 0]

    # The fixed membership map supplies the return and breadth panels. The
    # user-facing target mode decides whether market outperformance is part
    # of the sustainability label.
    future_ret = rolling_sum(theme_logret, HORIZON)
    future_ret = np.roll(future_ret, -HORIZON, axis=0)
    future_ret[-HORIZON:, :] = np.nan
    future_market = rolling_sum(market_logret[:, None], HORIZON)[:, 0]
    future_market = np.roll(future_market, -HORIZON)
    future_market[-HORIZON:] = np.nan
    future_breadth = rolling_mean(breadth, HORIZON)
    future_breadth = np.roll(future_breadth, -HORIZON, axis=0)
    future_breadth[-HORIZON:, :] = np.nan
    labels = make_sustainability_labels(
        future_ret, future_market, future_breadth, breadth_floor=0.52,
        require_market_outperformance=require_market_outperformance)
    label_valid = (np.isfinite(future_ret) & np.isfinite(future_market[:, None]) &
                   np.isfinite(future_breadth) & (counts >= 5))

    matured_label_rate21 = matured_rolling_mean(labels, label_valid, 21, HORIZON)
    matured_label_rate63 = matured_rolling_mean(labels, label_valid, 63, HORIZON)
    matured_label_rate126 = matured_rolling_mean(labels, label_valid, 126, HORIZON)
    matured_label_rate252 = matured_rolling_mean(labels, label_valid, 252, HORIZON)
    matured_positive_return_rate63 = matured_rolling_mean(
        (future_ret > 0).astype(np.float32), label_valid, 63, HORIZON)
    matured_broad_rate63 = matured_rolling_mean(
        (future_breadth > 0.52).astype(np.float32), label_valid, 63, HORIZON)
    matured_forward_return_mean63 = matured_rolling_mean(
        future_ret, label_valid, 63, HORIZON)
    matured_forward_breadth_mean63 = matured_rolling_mean(
        future_breadth, label_valid, 63, HORIZON)

    excess60 = ret60 - market60[:, None]
    excess20 = ret20 - market20[:, None]

    features = np.stack([
        theme_logret, ret3, ret5, ret10, ret20, ret60,
        ret5 - market5[:, None], ret20 - market20[:, None],
        breadth, b5, b10, b20, sb5, sb20, vol5, vol20, disp5, disp20,
        b5 - b20, ret5 - ret20 / 4.0, amt5, amt20, amt5 - amt20,
        np.broadcast_to(size, counts.shape), coverage,
        np.broadcast_to(market20[:, None], counts.shape),
        np.broadcast_to(market_breadth20[:, None], counts.shape),
        rank_rows(ret5), rank_rows(ret20), rank_rows(b20), rank_rows(amt5),
        ret2, ret8, ret15, ret40, ret120, ret250, excess60, b3, b60,
        limit5, limit20, down5, down20, rolling_mean((theme_logret > 0).astype(np.float32), 5),
        daily_positive_rate20, trend_efficiency20, drawdown20,
        return_vol_adjusted20, gap5, gap20, intraday5, intraday20,
        range5, range20, location5, location20, amt5 - amt60,
        np.broadcast_to(market5[:, None], counts.shape),
        np.broadcast_to(market60[:, None], counts.shape),
        np.broadcast_to(market_breadth5[:, None], counts.shape),
        np.broadcast_to(market_breadth60[:, None], counts.shape),
        np.broadcast_to(market_vol20[:, None], counts.shape),
        rank_rows(ret10), rank_rows(ret60), rank_rows(excess20),
        rank_rows(b5), rank_rows(limit5), rank_rows(down5), rank_rows(vol20),
        matured_label_rate21, matured_label_rate63, matured_label_rate126,
        matured_label_rate252, matured_positive_return_rate63,
        matured_broad_rate63, matured_forward_return_mean63,
        matured_forward_breadth_mean63,
    ], axis=2).astype(np.float32)
    # Cross-sectional features are all point-in-time ranks; no full-sample scaling.
    feature_valid = counts >= 5
    return stock_returns, features, labels, label_valid, feature_valid, {
        "counts": counts, "mean_ret": mean_ret, "breadth": breadth,
        "strong_breadth": strong_breadth, "limit_breadth": limit_breadth,
        "down_breadth": down_breadth, "ret5": ret5, "ret20": ret20,
        "ret10": rolling_sum(theme_logret, HORIZON),
        "future_ret": future_ret, "vol20": vol20,
        "theme_log_amount": theme_log_amount, "future_breadth": future_breadth,
        "theme_logret": theme_logret, "market_logret": market_logret,
        "market_breadth": market_breadth,
        "matured_label_rate63": matured_label_rate63,
    }


def stock_scores(theme_idx: int, t: int, members: list[int], close: np.ndarray,
                 stock_returns: np.ndarray, amount: np.ndarray):
    if t < 65:
        return {}
    members_arr = np.asarray(members, dtype=np.int32)
    recent_returns = stock_returns[t - 19:t + 1, members_arr]
    # Skip the latest five sessions for the medium-term momentum variant.
    returns60 = stock_returns[t - 64:t - 4, members_arr]
    n20 = np.isfinite(recent_returns).sum(axis=0)
    n60 = np.isfinite(returns60).sum(axis=0)
    # Build momentum from cleaned daily returns, not raw price ratios that can
    # cross an unadjusted split/corporate-action discontinuity.
    m20 = np.expm1(np.nansum(np.log1p(np.where(np.isfinite(recent_returns),
                                               recent_returns, 0.0)), axis=0))
    m60 = np.expm1(np.nansum(np.log1p(np.where(np.isfinite(returns60),
                                               returns60, 0.0)), axis=0))
    clean20 = np.nan_to_num(recent_returns, nan=0.0)
    mean20 = clean20.sum(axis=0) / np.maximum(n20, 1)
    vol20 = np.sqrt(np.sum(np.where(np.isfinite(recent_returns),
                                    (clean20 - mean20[None, :]) ** 2, 0.0), axis=0) /
                    np.maximum(n20, 1))
    recent_amount = amount[t - 9:t + 1, members_arr]
    amount_n = np.isfinite(recent_amount).sum(axis=0)
    sorted_amount = np.sort(np.where(np.isfinite(recent_amount), recent_amount, np.inf), axis=0)
    liquid = sorted_amount[amount_n // 2, np.arange(len(members_arr))]
    now = close[t, members_arr]
    recent_close = close[t - 19:t + 1, members_arr]
    highs = np.max(np.where(np.isfinite(recent_close), recent_close, -np.inf), axis=0)
    proximity = now / highs - 1.0
    good = (np.isfinite(now) & (now > 0) & (n20 >= 18) & (n60 >= 54) &
            np.isfinite(m20) & np.isfinite(m60) & np.isfinite(vol20) &
            np.isfinite(liquid) & (amount_n >= 5) & (liquid >= 5_000_000) &
            np.isfinite(proximity))
    if not good.any():
        return {}
    ix = members_arr[good]
    m20, m60, vol20, liquid, proximity = (m20[good], m60[good], vol20[good],
                                          liquid[good], proximity[good])
    momentum_rank = rankdata(m20, method="average")
    liquidity_rank = rankdata(np.log1p(liquid), method="average")
    rank_denominator = max(len(ix) - 1, 1)
    momentum_percentile = (momentum_rank - 1.0) / rank_denominator
    liquidity_percentile = (liquidity_rank - 1.0) / rank_denominator
    return {
        "momentum_20d": (ix, m20),
        "risk_adjusted_20d": (ix, m20 / (vol20 + 0.005)),
        "momentum_60d_skip5": (ix, m60 / (vol20 + 0.005)),
        "momentum_60d_skip5_raw": (ix, m60),
        "risk_adjusted_60d_skip5": (ix, m60 / (vol20 + 0.005)),
        "low_volatility_20d": (ix, -vol20),
        "liquidity_20d": (ix, np.log1p(liquid)),
        "momentum_liquidity": (ix, momentum_percentile + liquidity_percentile),
        "breakout_20d": (ix, m20 + 0.05 * (proximity >= -0.02)),
        # This variant holds cash when every member has negative 20-session
        # momentum instead of forcing a long position in the least-bad stock.
        "positive_momentum_low_vol": (ix, np.where(m20 > 0, -vol20, np.nan)),
        "positive_momentum_low_vol_m5": (ix, np.where(m20 >= 0.05, -vol20, np.nan)),
        "positive_momentum_low_vol_m10": (ix, np.where(m20 >= 0.10, -vol20, np.nan)),
        "positive_momentum_low_vol_volcap20": (
            ix, np.where((m20 > 0) & (vol20 <= 0.020), -vol20, np.nan)),
        "positive_momentum_low_vol_volcap25": (
            ix, np.where((m20 > 0) & (vol20 <= 0.025), -vol20, np.nan)),
        "positive_momentum_low_vol_m5_volcap25": (
            ix, np.where((m20 >= 0.05) & (vol20 <= 0.025), -vol20, np.nan)),
        "liquid_momentum": (ix, m20 * np.minimum(2.0, np.sqrt(liquid / 20_000_000.0))),
    }


def make_lightgbm_classifier(args):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        objective="binary", n_estimators=args.max_iter * 2,
        learning_rate=args.learning_rate, num_leaves=args.num_leaves, max_depth=-1,
        min_child_samples=args.min_child_samples,
        reg_lambda=args.reg_lambda, reg_alpha=args.reg_alpha,
        colsample_bytree=0.9, subsample=0.85, subsample_freq=1,
        max_bin=63, random_state=42, n_jobs=-1, verbosity=-1,
    )


def main(args):
    dates, themes, stocks, stock_names, membership, prices, loaded = load_inputs(
        args.price_dir, args.mapping, args.supplement)
    absolute_sustainability = args.target in (
        "sustainability_absolute", "sustainability_absolute_rank",
        "sustainability_factorized")
    stock_returns, features, labels, label_valid, feature_valid, panels = aggregate_panel(
        dates, themes, stocks, membership, prices,
        require_market_outperformance=not absolute_sustainability)
    rank_target = cross_sectional_rank_target(panels["future_ret"], label_valid)
    return_positive_target = (panels["future_ret"] > 0.0).astype(np.float32)
    broad_participation_target = (panels["future_breadth"] > 0.52).astype(np.float32)
    sustainability_targets = {
        "sustainability", "sustainability_rank",
        "sustainability_absolute", "sustainability_absolute_rank",
        "sustainability_factorized",
    }
    ranking_targets = {
        "return_rank", "sustainability_rank", "sustainability_absolute_rank",
    }
    binary_targets = {"sustainability", "sustainability_absolute",
                      "sustainability_factorized"}
    if args.target in sustainability_targets:
        target_values = labels
    else:
        target_values = rank_target
    if args.target in ranking_targets and args.target != "return_rank" and args.model != "lightgbm":
        raise ValueError(f"{args.target} requires --model lightgbm")
    if args.target == "sustainability_factorized" and args.model != "lightgbm":
        raise ValueError("sustainability_factorized requires --model lightgbm")
    n_dates, n_themes, _ = features.shape
    selected_feature_names = feature_names_for_profile(args.feature_profile)
    feature_indices = np.asarray([FEATURE_NAMES.index(name) for name in selected_feature_names],
                                 dtype=np.int32)
    n_features = len(selected_feature_names)
    date_years = np.asarray([int(d[:4]) for d in dates])
    flat_x = features.reshape(-1, len(FEATURE_NAMES))[:, feature_indices]
    flat_y = target_values.reshape(-1)
    flat_return_positive = return_positive_target.reshape(-1)
    flat_broad_participation = broad_participation_target.reshape(-1)
    flat_label_valid = label_valid.reshape(-1)
    flat_feature_valid = feature_valid.reshape(-1)
    pred = np.full((n_dates, n_themes), np.nan, dtype=np.float32)
    return_positive_pred = (np.full((n_dates, n_themes), np.nan, dtype=np.float32)
                            if args.target == "sustainability_factorized" else None)
    broad_participation_pred = (np.full((n_dates, n_themes), np.nan, dtype=np.float32)
                                if args.target == "sustainability_factorized" else None)
    folds = []
    feature_importances = []
    for year in range(args.test_start_year, args.test_end_year + 1):
        test_days = np.where(date_years == year)[0]
        if not len(test_days):
            continue
        # A label at t uses sessions t+1..t+HORIZON. Only rows ending before
        # the first test session are allowed into training.
        train_days = matured_train_days(
            int(test_days[0]), HORIZON, args.train_lookback_sessions)
        # Overlapping forward windows can make the training panel look much
        # larger than its effective independent sample size.  Keep this
        # optional and deterministic so it can be tested without changing
        # the point-in-time boundary.
        if args.training_stride > 1:
            train_days = train_days[::args.training_stride]
        train_flat_idx = (train_days[:, None] * n_themes + np.arange(n_themes)[None, :]).ravel()
        train_mask = flat_label_valid[train_flat_idx] & flat_feature_valid[train_flat_idx]
        train_mask &= np.isfinite(flat_y[train_flat_idx])
        train_idx = train_flat_idx[train_mask]
        test_flat_idx = (test_days[:, None] * n_themes + np.arange(n_themes)[None, :]).ravel()
        test_mask = flat_feature_valid[test_flat_idx] & np.all(np.isfinite(flat_x[test_flat_idx]), axis=1)
        test_idx = test_flat_idx[test_mask]
        has_target_classes = len(np.unique(flat_y[train_idx])) >= 2
        if args.target == "sustainability_factorized":
            has_target_classes = (
                len(np.unique(flat_return_positive[train_idx])) >= 2 and
                len(np.unique(flat_broad_participation[train_idx])) >= 2)
        if len(train_idx) < 5000 or not has_target_classes or not len(test_idx):
            folds.append({"year": year, "status": "insufficient_training", "train_rows": int(len(train_idx))})
            continue
        if args.target == "sustainability_factorized":
            model = None
        elif args.target in ranking_targets:
            if args.model == "lightgbm":
                from lightgbm import LGBMRanker
                model = LGBMRanker(
                    objective="lambdarank",
                    label_gain=([0, 1] if args.target in (
                        "sustainability_rank", "sustainability_absolute_rank")
                                else [0, 1, 3, 7, 15]),
                    n_estimators=args.max_iter * 2,
                    learning_rate=args.learning_rate, num_leaves=args.num_leaves, max_depth=-1,
                    min_child_samples=args.min_child_samples,
                    reg_lambda=args.reg_lambda, reg_alpha=args.reg_alpha,
                    lambdarank_truncation_level=args.lambdarank_truncation_level,
                    colsample_bytree=0.9, subsample=0.85, subsample_freq=1,
                    max_bin=63, random_state=42, n_jobs=-1, verbosity=-1,
                )
            else:
                model = HistGradientBoostingRegressor(
                    loss="squared_error", learning_rate=0.07, max_iter=args.max_iter,
                    max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=2.0,
                    early_stopping=False, random_state=42,
                )
        elif args.model == "lightgbm":
            model = make_lightgbm_classifier(args)
        else:
            model = HistGradientBoostingClassifier(
                learning_rate=0.07, max_iter=args.max_iter, max_leaf_nodes=15,
                min_samples_leaf=100, l2_regularization=2.0,
                early_stopping=False, random_state=42,
            )
        if args.target == "sustainability_factorized":
            return_model = make_lightgbm_classifier(args)
            breadth_model = make_lightgbm_classifier(args)
            return_model.fit(flat_x[train_idx], flat_return_positive[train_idx].astype(np.int8))
            breadth_model.fit(flat_x[train_idx], flat_broad_participation[train_idx].astype(np.int8))
            for component, component_model, component_labels in (
                    ("return_positive", return_model, flat_return_positive[train_idx].astype(np.int8)),
                    ("breadth_positive", breadth_model, flat_broad_participation[train_idx].astype(np.int8))):
                gain_importance = component_model.booster_.feature_importance(importance_type="gain")
                split_importance = component_model.booster_.feature_importance(importance_type="split")
                feature_importances.extend({
                    "year": int(year), "component": component, "feature": name,
                    "gain": float(gain), "splits": int(splits),
                } for name, gain, splits in zip(
                    selected_feature_names, gain_importance, split_importance))
        elif args.target in ranking_targets and args.model == "lightgbm":
            if args.target in ("sustainability_rank", "sustainability_absolute_rank"):
                relevance = flat_y[train_idx].astype(np.int32)
            else:
                relevance = np.minimum(4, np.floor(flat_y[train_idx] * 5)).astype(np.int32)
            model.fit(flat_x[train_idx], relevance,
                      group=ranking_group_sizes(train_idx, n_themes))
        else:
            model.fit(flat_x[train_idx], flat_y[train_idx].astype(np.int8)
                      if args.target in binary_targets
                      else flat_y[train_idx])
        if args.target == "sustainability_factorized":
            # Component models already exported their importances above.
            pass
        elif args.model == "lightgbm":
            gain_importance = model.booster_.feature_importance(importance_type="gain")
            split_importance = model.booster_.feature_importance(importance_type="split")
            feature_importances.extend({
                "year": int(year), "feature": name,
                "gain": float(gain), "splits": int(splits),
            } for name, gain, splits in zip(selected_feature_names, gain_importance, split_importance))
        if args.target == "sustainability_factorized":
            return_scores = return_model.predict_proba(flat_x[test_idx])[:, 1].astype(np.float32)
            breadth_scores = breadth_model.predict_proba(flat_x[test_idx])[:, 1].astype(np.float32)
            scores = combine_sustainability_component_scores(return_scores, breadth_scores)
            return_positive_pred.ravel()[test_idx] = return_scores
            broad_participation_pred.ravel()[test_idx] = breadth_scores
        elif args.model == "lightgbm":
            scores = model.booster_.predict(flat_x[test_idx]).astype(np.float32)
        elif args.target in ranking_targets:
            scores = model.predict(flat_x[test_idx]).astype(np.float32)
        else:
            scores = model.predict_proba(flat_x[test_idx])[:, 1].astype(np.float32)
        pred.ravel()[test_idx] = scores
        metric_idx = test_idx[flat_label_valid[test_idx] & np.isfinite(flat_y[test_idx])]
        metric_scores = pred.ravel()[metric_idx]
        metric_labels = flat_y[metric_idx]
        fold = {"year": year, "status": "ok", "train_rows": int(len(train_idx)),
                "test_rows": int(len(test_idx)), "matured_test_rows": int(len(metric_idx))}
        if args.target in ranking_targets and args.model == "lightgbm":
            fold["train_date_groups"] = int(len(ranking_group_sizes(train_idx, n_themes)))
        if args.target in ranking_targets:
            if args.target == "return_rank":
                fold["mean_daily_rank_ic"] = mean_daily_rank_ic(
                    pred[test_days], rank_target[test_days], label_valid[test_days])
            else:
                fold["mean_daily_auc"] = mean_daily_auc(
                    pred[test_days], labels[test_days], label_valid[test_days])
            fold["top1_mean_forward_log_return"] = top1_forward_mean(
                pred[test_days], panels["future_ret"][test_days], label_valid[test_days])
        else:
            fold_labels = metric_labels.astype(np.int8)
            fold_predictions = metric_scores >= 0.5
            fold["positive_rate"] = float(fold_labels.mean()) if len(fold_labels) else None
            fold["brier"] = (float(brier_score_loss(fold_labels, metric_scores))
                              if len(fold_labels) and
                              args.target != "sustainability_factorized" else None)
            fold["accuracy"] = float(accuracy_score(fold_labels, fold_predictions)) if len(fold_labels) else None
            fold["precision_at_0_5"] = float(precision_score(
                fold_labels, fold_predictions, zero_division=0)) if len(fold_labels) else None
            fold["recall_at_0_5"] = float(recall_score(
                fold_labels, fold_predictions, zero_division=0)) if len(fold_labels) else None
            fold["f1_at_0_5"] = float(f1_score(
                fold_labels, fold_predictions, zero_division=0)) if len(fold_labels) else None
            if len(np.unique(fold_labels)) == 2:
                fold["auc"] = float(roc_auc_score(fold_labels, metric_scores))
                fold["average_precision"] = float(average_precision_score(
                    fold_labels, metric_scores))
        folds.append(fold)
        print(f"walk-forward {year}: trained {len(train_idx):,} theme-days, predicted {len(test_idx):,}", flush=True)

    daily_top1_idx = np.full(n_dates, -1, dtype=np.int32)
    daily_top1_score = np.full(n_dates, np.nan, dtype=np.float32)
    for t in range(n_dates):
        eligible = np.isfinite(pred[t]) & np.isfinite(panels["ret5"][t])
        if eligible.any():
            daily_top1_idx[t] = int(np.nanargmax(np.where(eligible, pred[t], np.nan)))
            daily_top1_score[t] = pred[t, daily_top1_idx[t]]
    confidence_threshold = rolling_past_quantile(
        daily_top1_score, window=args.confidence_gate_window,
        quantile=args.confidence_gate_quantile,
        min_history=args.confidence_gate_min_history)
    confidence_selected = (np.isfinite(daily_top1_score) &
                           np.isfinite(confidence_threshold) &
                           (daily_top1_score >= confidence_threshold))
    daily_top1_labels = np.full(n_dates, np.nan, dtype=np.float32)
    for t, theme_idx in enumerate(daily_top1_idx):
        if theme_idx >= 0 and label_valid[t, theme_idx]:
            daily_top1_labels[t] = labels[t, theme_idx]
    confidence_gate_metrics = precision_gate_metrics(
        daily_top1_labels, daily_top1_score, confidence_threshold,
        np.isfinite(daily_top1_labels))

    theme_stock_indices = []
    for row in range(n_themes):
        theme_stock_indices.append(membership.getrow(row).indices.tolist())
    close, open_, high, low, amount = (prices[k] for k in ("close", "open", "high", "low", "amount"))
    all_trades = []
    test_signal_days = [i for i in range(n_dates)
                        if date_years[i] >= args.test_start_year and np.isfinite(pred[i]).any()]
    if test_signal_days:
        anchor = test_signal_days[0]
    else:
        anchor = 0
    for t in range(anchor, n_dates - args.hold_days - 1, args.rebalance_every):
        if date_years[t] < args.test_start_year or not np.isfinite(pred[t]).any():
            continue
        eligible = np.isfinite(pred[t])
        ml_idx = int(daily_top1_idx[t])
        naive_scores = panels["ret5"][t]
        naive_idx = int(np.nanargmax(np.where(eligible & np.isfinite(naive_scores), naive_scores, np.nan)))
        picks = [("ml_top1", ml_idx), ("trailing_5d_top1", naive_idx)]
        if confidence_selected[t]:
            picks.append(("ml_top1_gated", ml_idx))
        for theme_method, theme_idx in picks:
            ranked = stock_scores(theme_idx, t, theme_stock_indices[theme_idx], close,
                                  stock_returns, amount)
            for method, (candidate_idx, scores) in ranked.items():
                if not len(scores) or not np.isfinite(scores).any():
                    continue
                j = int(candidate_idx[np.nanargmax(scores)])
                entry_t, exit_t = t + 1, t + args.hold_days
                entry, exit_price = float(open_[entry_t, j]), float(close[exit_t, j])
                if not (np.isfinite(entry) and np.isfinite(exit_price) and entry > 0 and exit_price > 0):
                    all_trades.append({"signal_date": dates[t], "theme_method": theme_method,
                                       "theme": themes[theme_idx], "stock_method": method,
                                       "code": stocks[j], "status": "missing_execution_bar"})
                    continue
                holding_returns = stock_returns[entry_t:exit_t + 1, j]
                if not np.isfinite(holding_returns).all():
                    all_trades.append({"signal_date": dates[t], "theme_method": theme_method,
                                       "theme": themes[theme_idx], "stock_method": method,
                                       "code": stocks[j], "status": "invalid_price_jump_or_missing"})
                    continue
                previous_close = float(close[t, j])
                opening_gap = entry / previous_close - 1.0 if previous_close > 0 else np.nan
                if not np.isfinite(opening_gap) or abs(opening_gap) > 0.35:
                    all_trades.append({"signal_date": dates[t], "theme_method": theme_method,
                                       "theme": themes[theme_idx], "stock_method": method,
                                       "code": stocks[j], "status": "invalid_opening_gap"})
                    continue
                buy_fee = args.commission + args.transfer
                sell_fee = args.commission + args.transfer + args.stamp_tax
                ret = (exit_price / entry) * (1.0 - buy_fee) * (1.0 - sell_fee) - 1.0
                all_trades.append({"signal_date": dates[t], "entry_date": dates[entry_t],
                                   "exit_date": dates[exit_t], "theme_method": theme_method,
                                   "theme": themes[theme_idx], "theme_probability": float(pred[t, theme_idx]),
                                   "stock_method": method, "code": stocks[j],
                                   "stock_score": float(scores[np.where(candidate_idx == j)[0][0]]),
                                   "entry_open": entry, "exit_close": exit_price,
                                   "_entry_idx": entry_t, "_exit_idx": exit_t,
                                   "_stock_idx": j,
                                   "return": ret, "status": "traded"})

    trades = pd.DataFrame(all_trades)
    summaries = []
    equity_curves = []
    if not trades.empty:
        traded = trades[trades.status == "traded"]
        for (theme_method, stock_method), group in traded.groupby(["theme_method", "stock_method"]):
            group = group.sort_values("_entry_idx")
            r = group["return"].to_numpy(dtype=float)
            daily = np.zeros(n_dates, dtype=np.float64)
            for _, trade in group.iterrows():
                entry_t, exit_t, j = int(trade._entry_idx), int(trade._exit_idx), int(trade._stock_idx)
                daily[entry_t] = (close[entry_t, j] / open_[entry_t, j]) * (1.0 - args.commission - args.transfer) - 1.0
                for day in range(entry_t + 1, exit_t + 1):
                    daily[day] = close[day, j] / close[day - 1, j] - 1.0
                daily[exit_t] = (1.0 + daily[exit_t]) * (1.0 - args.commission - args.transfer - args.stamp_tax) - 1.0
            first_day, last_day = int(group._entry_idx.min()), int(group._exit_idx.max())
            period_daily = daily[first_day:last_day + 1]
            equity = np.cumprod(1.0 + period_daily)
            peak = np.maximum.accumulate(np.r_[1.0, equity])
            dd = equity / peak[1:] - 1.0
            years = max(len(period_daily) / 252.0, 1.0 / 252.0)
            summaries.append({"theme_method": theme_method, "stock_method": stock_method,
                              "trades": int(len(r)), "total_return": float(equity[-1] - 1.0),
                              "annualized_return": float(equity[-1] ** (1.0 / years) - 1.0),
                              "max_drawdown_daily": float(dd.min()),
                              "win_rate": float(np.mean(r > 0)), "mean_trade_return": float(np.mean(r)),
                              "median_trade_return": float(np.median(r))})
            values = np.r_[1.0, equity]
            equity_curves.extend({"theme_method": theme_method, "stock_method": stock_method,
                                  "date": dates[first_day - 1 + i],
                                  "equity": float(value)} for i, value in enumerate(values))
    oos_idx = np.flatnonzero(np.isfinite(pred) & label_valid)
    oos_y = labels.ravel()[oos_idx].astype(np.int8)
    oos_p = pred.ravel()[oos_idx]
    oos_years = np.repeat(date_years, n_themes)[oos_idx]
    fixed_quantile_rows = fixed_development_quantile_sweep(
        oos_y, oos_p, oos_years, development_end_year=2023)
    top1_rows = []
    naive_hit = []
    top1_future_returns = []
    naive_future_returns = []
    top1_predictions = []
    oos_theme_rows = []
    for t in range(n_dates):
        if daily_top1_idx[t] < 0:
            continue
        eligible = np.isfinite(pred[t]) & np.isfinite(panels["ret5"][t])
        if not eligible.any():
            continue
        ml_theme = int(daily_top1_idx[t])
        recent_theme = int(np.nanargmax(np.where(eligible, panels["ret5"][t], np.nan)))
        theme_row = {"date": dates[t], "ml_theme": themes[ml_theme],
                     "ml_probability": (None if args.target == "sustainability_factorized"
                                       else float(pred[t, ml_theme])),
                     "ml_score": float(pred[t, ml_theme]),
                     "ml_sustainability": int(labels[t, ml_theme]) if label_valid[t, ml_theme] else None,
                     "ml_forward_log_return": float(panels["future_ret"][t, ml_theme])
                     if label_valid[t, ml_theme] else None,
                     "trailing_5d_theme": themes[recent_theme],
                     "trailing_5d_probability": (None if args.target == "sustainability_factorized"
                                                 else float(pred[t, recent_theme])),
                     "trailing_5d_score": float(pred[t, recent_theme]),
                     "trailing_5d_sustainability": int(labels[t, recent_theme])
                     if label_valid[t, recent_theme] else None,
                     "trailing_5d_forward_log_return": float(panels["future_ret"][t, recent_theme])
                     if label_valid[t, recent_theme] else None,
                     "confidence_gate_threshold": float(confidence_threshold[t])
                     if np.isfinite(confidence_threshold[t]) else None,
                     "confidence_gate_selected": bool(confidence_selected[t]),
                     "gated_theme": themes[ml_theme] if confidence_selected[t] else None}
        if args.target == "sustainability_factorized":
            theme_row["positive_return_score"] = float(return_positive_pred[t, ml_theme])
            theme_row["broad_participation_score"] = float(broad_participation_pred[t, ml_theme])
        oos_theme_rows.append(theme_row)
        if label_valid[t, ml_theme] and label_valid[t, recent_theme]:
            top1_rows.append(float(labels[t, ml_theme]))
            naive_hit.append(float(labels[t, recent_theme]))
            top1_future_returns.append(float(panels["future_ret"][t, ml_theme]))
            naive_future_returns.append(float(panels["future_ret"][t, recent_theme]))
            top1_predictions.append(float(pred[t, ml_theme]))
    prevalence = float(oos_y.mean()) if len(oos_y) else 0.0
    top1_metric_days = np.flatnonzero(np.isfinite(daily_top1_labels))
    selective_days = top1_metric_days[confidence_selected[top1_metric_days]]
    selective_labels = daily_top1_labels[selective_days]
    model_metrics = {"oos_theme_day_rows": int(len(oos_idx)),
                     "oos_sustainability_rate": prevalence if len(oos_y) else None,
                     "brier": (float(brier_score_loss(oos_y, oos_p))
                               if args.target in ("sustainability", "sustainability_absolute")
                               and len(oos_y) else None),
                     "constant_prevalence_brier": (
                         float(prevalence * (1.0 - prevalence))
                         if len(oos_y) and args.target != "sustainability_factorized" else None),
                     "accuracy": (float(accuracy_score(oos_y, oos_p >= 0.5))
                                  if args.target in binary_targets
                                  and len(oos_y) else None),
                     "precision_at_0_5": (float(precision_score(
                         oos_y, oos_p >= 0.5, zero_division=0))
                         if args.target in binary_targets
                         and len(oos_y) else None),
                     "recall_at_0_5": (float(recall_score(
                         oos_y, oos_p >= 0.5, zero_division=0))
                         if args.target in binary_targets
                         and len(oos_y) else None),
                     "f1_at_0_5": (float(f1_score(
                         oos_y, oos_p >= 0.5, zero_division=0))
                         if args.target in binary_targets
                         and len(oos_y) else None),
                     "average_precision": (float(average_precision_score(oos_y, oos_p))
                                           if args.target in binary_targets
                                           and len(oos_y) and
                                           len(np.unique(oos_y)) == 2 else None),
                     "mean_daily_rank_ic": (mean_daily_rank_ic(pred, rank_target, label_valid)
                                             if args.target == "return_rank" and len(oos_idx) else None),
                     "mean_daily_auc": (mean_daily_auc(pred, labels, label_valid)
                                        if args.target in ("sustainability_rank",
                                                           "sustainability_absolute_rank")
                                        and len(oos_idx) else None),
                     "top1_sustainability_rate": float(np.mean(top1_rows)) if top1_rows else None,
                     "selective_top1_precision": confidence_gate_metrics["precision"],
                     "selective_top1_coverage": confidence_gate_metrics["coverage"],
                     "selective_top1_recall": confidence_gate_metrics["recall"],
                     "selective_top1_days": confidence_gate_metrics["selected_days"],
                     "trailing_5d_top1_sustainability_rate": float(np.mean(naive_hit)) if naive_hit else None,
                     f"top1_mean_forward_{HORIZON}d_log_return": float(np.mean(top1_future_returns)) if top1_future_returns else None,
                     f"trailing_5d_top1_mean_forward_{HORIZON}d_log_return": float(np.mean(naive_future_returns)) if naive_future_returns else None,
                     "top1_mean_model_score": float(np.mean(top1_predictions)) if top1_predictions else None,
                     "auc": (float(roc_auc_score(oos_y, oos_p))
                             if args.target in binary_targets
                             and len(oos_y) and
                             len(np.unique(oos_y)) == 2 else None)}
    if args.target == "sustainability_factorized":
        return_oos = return_positive_pred.ravel()[oos_idx]
        breadth_oos = broad_participation_pred.ravel()[oos_idx]
        return_labels = flat_return_positive[oos_idx].astype(np.int8)
        breadth_labels = flat_broad_participation[oos_idx].astype(np.int8)
        model_metrics["component_metrics"] = {
            "positive_return": {
                "prevalence": float(return_labels.mean()),
                "auc": float(roc_auc_score(return_labels, return_oos)),
                "average_precision": float(average_precision_score(return_labels, return_oos)),
                "precision_at_0_5": float(precision_score(
                    return_labels, return_oos >= 0.5, zero_division=0)),
                "recall_at_0_5": float(recall_score(
                    return_labels, return_oos >= 0.5, zero_division=0)),
            },
            "broad_participation": {
                "prevalence": float(breadth_labels.mean()),
                "auc": float(roc_auc_score(breadth_labels, breadth_oos)),
                "average_precision": float(average_precision_score(breadth_labels, breadth_oos)),
                "precision_at_0_5": float(precision_score(
                    breadth_labels, breadth_oos >= 0.5, zero_division=0)),
                "recall_at_0_5": float(recall_score(
                    breadth_labels, breadth_oos >= 0.5, zero_division=0)),
            },
        }
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fixed_quantile_rows).to_csv(
        output / "fixed_development_threshold_sweep.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(oos_theme_rows).to_csv(output / "theme_oos_top1.csv", index=False, encoding="utf-8-sig")
    confidence_rows = []
    for year in sorted(set(date_years[top1_metric_days].tolist())):
        year_days = top1_metric_days[date_years[top1_metric_days] == year]
        year_selected = year_days[confidence_selected[year_days]]
        year_labels = np.asarray([labels[t, daily_top1_idx[t]] for t in year_days])
        selected_labels = np.asarray([labels[t, daily_top1_idx[t]] for t in year_selected])
        confidence_rows.append({
            "year": int(year), "eligible_days": int(len(year_days)),
            "selected_days": int(len(year_selected)),
            "coverage": float(len(year_selected) / len(year_days)) if len(year_days) else None,
            "top1_precision": float(np.mean(year_labels)) if len(year_labels) else None,
            "selective_precision": float(np.mean(selected_labels)) if len(selected_labels) else None,
            "selective_recall": (float(np.sum(selected_labels > 0) / np.sum(year_labels > 0))
                                 if np.sum(year_labels > 0) else None),
        })
    pd.DataFrame(confidence_rows).to_csv(
        output / "confidence_gate_metrics.csv", index=False, encoding="utf-8-sig")
    score_t, score_j = np.where(np.isfinite(pred))
    score_frame = pd.DataFrame({
        "date": np.asarray(dates)[score_t],
        "theme": np.asarray(themes, dtype=object)[score_j],
        "score": pred[score_t, score_j],
    })
    if args.target == "sustainability_factorized":
        score_frame["positive_return_score"] = return_positive_pred[score_t, score_j]
        score_frame["broad_participation_score"] = broad_participation_pred[score_t, score_j]
    score_frame.to_csv(
        output / "theme_oos_scores.csv", index=False, encoding="utf-8-sig")
    trades.drop(columns=[c for c in trades.columns if c.startswith("_")], errors="ignore").to_csv(
        output / "trades.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(folds).to_csv(output / "walk_forward_folds.csv", index=False, encoding="utf-8-sig")
    if feature_importances:
        pd.DataFrame(feature_importances).to_csv(
            output / "feature_importance.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries).sort_values("annualized_return", ascending=False).to_csv(
        output / "strategy_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(equity_curves).to_csv(output / "equity_curves.csv", index=False, encoding="utf-8-sig")
    gate_rows = []
    if not trades.empty:
        oos_dates = [i for i, year in enumerate(date_years) if args.test_start_year <= year <= args.test_end_year]
        period_start = min(oos_dates) if oos_dates else 0
        period_end = min(max(oos_dates) + args.hold_days, n_dates - 1) if oos_dates else n_dates - 1
        segments = {
            "oos_all": (period_start, period_end),
            "validation_2019_2023": (int(np.where(date_years == 2019)[0][0]),
                                     int(np.where(date_years == 2023)[0][-1]))
            if np.any(date_years == 2019) and np.any(date_years == 2023) else (period_start, period_end),
            "holdout_2024_2026": (int(np.where(date_years == 2024)[0][0]),
                                  min(int(np.where(date_years == 2026)[0][-1]) + args.hold_days, n_dates - 1))
            if np.any(date_years == 2024) and np.any(date_years == 2026) else (period_start, period_end),
        }
        for stock_method in sorted(trades.loc[trades.theme_method == "ml_top1", "stock_method"].dropna().unique()):
            method_trades = trades[(trades.theme_method == "ml_top1") &
                                   (trades.stock_method == stock_method) &
                                   (trades.status == "traded")]
            for threshold in (0.0, 0.30, 0.35, 0.40, 0.45, 0.50):
                selected = method_trades[method_trades.theme_probability >= threshold]
                daily = np.zeros(n_dates, dtype=np.float64)
                invested_days = 0
                for _, trade in selected.iterrows():
                    entry_t, exit_t, j = int(trade._entry_idx), int(trade._exit_idx), int(trade._stock_idx)
                    daily[entry_t] = (close[entry_t, j] / open_[entry_t, j]) * (1.0 - args.commission - args.transfer) - 1.0
                    for day in range(entry_t + 1, exit_t + 1):
                        daily[day] = close[day, j] / close[day - 1, j] - 1.0
                    daily[exit_t] = (1.0 + daily[exit_t]) * (1.0 - args.commission - args.transfer - args.stamp_tax) - 1.0
                    invested_days += exit_t - entry_t + 1
                for segment, (segment_start, segment_end) in segments.items():
                    returns = daily[segment_start:segment_end + 1]
                    values = np.cumprod(1.0 + returns)
                    peaks = np.maximum.accumulate(np.r_[1.0, values])[1:]
                    segment_trades = selected[(selected._entry_idx >= segment_start) &
                                              (selected._entry_idx <= segment_end)]
                    segment_invested_days = int(np.sum(segment_trades._exit_idx - segment_trades._entry_idx + 1))
                    gate_rows.append({"stock_method": stock_method, "probability_floor": threshold,
                                      "segment": segment,
                                      "trades": int(len(segment_trades)),
                                      "invested_day_ratio": float(segment_invested_days / max(len(returns), 1)),
                                      "total_return": float(values[-1] - 1.0) if len(values) else 0.0,
                                      "annualized_return": float(values[-1] ** (252.0 / max(len(values), 1)) - 1.0)
                                      if len(values) else 0.0,
                                      "max_drawdown_daily": float(np.min(values / peaks - 1.0)) if len(values) else 0.0,
                                      "sharpe_daily": float(np.mean(returns) / (np.std(returns) + 1e-12) * np.sqrt(252.0))
                                      if len(returns) else 0.0})
    pd.DataFrame(gate_rows).to_csv(output / "confidence_gate_sweep.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"date": dates[t],
                   # Keep the raw daily Top-1 available to downstream evaluators;
                   # confidence gating is an independent selection flag.
                   "theme": themes[daily_top1_idx[t]],
                   "raw_theme": themes[daily_top1_idx[t]],
                   "score": float(daily_top1_score[t]),
                   "probability": (None if args.target == "sustainability_factorized"
                                   else float(daily_top1_score[t])),
                   "confidence_gate_threshold": (float(confidence_threshold[t])
                                                  if np.isfinite(confidence_threshold[t]) else None),
                   "confidence_gate_selected": bool(confidence_selected[t])}
                  for t in range(n_dates) if daily_top1_idx[t] >= 0]).to_csv(
        output / "daily_ml_top_theme.csv", index=False, encoding="utf-8-sig")
    summary = {"data": {"start": dates[0], "end": dates[-1], "trading_days": len(dates),
                         "static_themes": len(themes), "static_stocks": len(stocks),
                         "stocks_with_price_files": loaded,
                         "daily_price_supplement": str(args.supplement) if args.supplement else None,
                         "theme_stock_links": int(membership.nnz),
                         "mapping_assumption": "current KPL membership treated as fixed historically"},
               "model": {"algorithm": args.model, "objective": args.target,
                         "training_parameters": {
                             "train_lookback_sessions": args.train_lookback_sessions,
                            "training_stride": args.training_stride,
                             "learning_rate": args.learning_rate,
                             "num_leaves": args.num_leaves,
                             "min_child_samples": args.min_child_samples,
                             "reg_lambda": args.reg_lambda,
                             "reg_alpha": args.reg_alpha,
                             "lambdarank_truncation_level": (
                                 args.lambdarank_truncation_level
                                 if args.target in ranking_targets else None),
                         },
                         "confidence_gate": {
                             "method": "daily Top-1 score compared with trailing quantile of prior OOS daily Top-1 scores",
                             "window_days": args.confidence_gate_window,
                             "quantile": args.confidence_gate_quantile,
                             "minimum_history_days": args.confidence_gate_min_history,
                             "uses_current_or_future_scores": False,
                         },
                         "target": (
                             f"factorized next-{HORIZON}-session theme return > 0 and positive breadth > 52%"
                             if args.target == "sustainability_factorized" else
                             f"next-{HORIZON}-session theme return > 0, "
                             "outperform mapped-universe average, and positive breadth > 52%"
                             if args.target in ("sustainability", "sustainability_rank") else
                             f"next-{HORIZON}-session theme return > 0 and positive breadth > 52%"
                             if args.target in ("sustainability_absolute",
                                                "sustainability_absolute_rank") else
                             f"daily cross-sectional rank of next-{HORIZON}-session theme log return"),
                         "signal_value_semantics": (
                             "product of separate positive-return and broad-participation probabilities; ranking score, not calibrated joint probability"
                             if args.target == "sustainability_factorized" else
                             "calibrated positive-class probability"
                             if args.target in ("sustainability", "sustainability_absolute") else
                             "unbounded LightGBM ranking score"
                             if args.target in ("sustainability_rank", "sustainability_absolute_rank") or
                             (args.target == "return_rank" and args.model == "lightgbm") else
                             "predicted daily cross-sectional return rank"),
                         "precision_threshold_evaluation": {
                             "method": "score quantiles fitted on OOS predictions through 2023, held fixed thereafter",
                             "development_end_year": 2023,
                             "uses_holdout_labels_for_threshold": False,
                         },
                         "horizon_sessions": HORIZON,
                         "feature_profile": args.feature_profile,
                         "features": selected_feature_names,
                         "walk_forward_folds": folds, "oos_metrics": model_metrics},
               "backtest": {"rebalance_every_sessions": args.rebalance_every,
                            "hold_sessions": args.hold_days, "entry": "T+1 open",
                            "exit": "entry-session close after configured holding sessions",
                            "costs_each_side": {"commission": args.commission,
                                                "transfer": args.transfer,
                                                "stamp_tax_sell": args.stamp_tax},
                            "stock_selection_comparison": summaries,
                            "limitations": ["Static KPL membership is frozen across history by design.",
                                            "Execution bars do not contain point-in-time price-limit queues or auction depth.",
                                            "Extreme one-day price discontinuities are excluded; point-in-time price-limit queues and auction depth are unavailable."]}}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"data": summary["data"], "model": summary["model"]["oos_metrics"],
                      "strategy_comparison": summaries}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--price-dir", type=Path, default=Path(r"D:\tool\dataset\csv_data"))
    parser.add_argument("--mapping", type=Path, default=Path(r"D:\tool\dataset\kpl_all_sector_stocks_details.csv"))
    parser.add_argument("--supplement", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("artifacts/outputs/kpl_theme_ml_walkforward"))
    parser.add_argument("--test-start-year", type=int, default=2019)
    parser.add_argument("--test-end-year", type=int, default=2026)
    parser.add_argument("--train-lookback-sessions", type=int, default=0,
                        help="0 uses all matured history; otherwise cap training to recent sessions")
    parser.add_argument("--training-stride", type=int, default=1,
                        help="use every Nth matured training session to reduce overlapping labels")
    parser.add_argument("--hold-days", type=int, default=5)
    parser.add_argument("--rebalance-every", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=60)
    parser.add_argument("--feature-profile", choices=tuple(FEATURE_PROFILES), default="expanded")
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--num-leaves", type=int, default=15)
    parser.add_argument("--min-child-samples", type=int, default=100)
    parser.add_argument("--reg-lambda", type=float, default=5.0)
    parser.add_argument("--reg-alpha", type=float, default=0.1)
    parser.add_argument("--lambdarank-truncation-level", type=int, default=30)
    parser.add_argument("--confidence-gate-window", type=int, default=252)
    parser.add_argument("--confidence-gate-quantile", type=float, default=0.90)
    parser.add_argument("--confidence-gate-min-history", type=int, default=126)
    parser.add_argument("--model", choices=("histgb", "lightgbm"), default="histgb")
    parser.add_argument("--target", choices=("sustainability", "sustainability_absolute",
                                              "return_rank", "sustainability_rank",
                                              "sustainability_absolute_rank",
                                              "sustainability_factorized"),
                        default="sustainability")
    # Persistence must be evaluated over odd, multi-session horizons.  Keep
    # the short horizons for comparability, while allowing the longer labels
    # needed to distinguish continuation from a one-day move.
    parser.add_argument("--horizon", type=int, choices=(5, 7, 9, 11, 21, 31, 63), default=9)
    parser.add_argument("--commission", type=float, default=0.0003)
    parser.add_argument("--transfer", type=float, default=0.00001)
    parser.add_argument("--stamp-tax", type=float, default=0.0005)
    args = parser.parse_args()
    if args.training_stride < 1:
        parser.error("--training-stride must be >= 1")
    HORIZON = args.horizon
    main(args)
