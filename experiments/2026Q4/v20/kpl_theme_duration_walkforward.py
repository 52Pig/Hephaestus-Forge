"""Walk-forward prediction of how long a KPL theme remains hot.

This module is deliberately separate from the fixed-horizon return classifier.
The target is a survival-style continuation event: at a signal-day close, the
theme must already be hot and remain hot for the requested number of future
sessions.  No stock selection or portfolio execution is evaluated here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from kpl_theme_ml_walkforward import (
    FEATURE_NAMES,
    aggregate_panel,
    feature_names_for_profile,
    fixed_development_quantile_sweep,
    load_inputs,
    matured_train_days,
    matured_rolling_mean,
    mean_daily_auc,
    ranking_group_sizes,
    rolling_mean,
    rolling_sum,
)


# Duration evaluation is intentionally performed on odd trading-day nodes.
# This keeps the survival grid aligned with the research protocol and avoids
# silently mixing the old even-day checkpoints into new experiments.
DEFAULT_DURATION_HORIZONS = tuple(range(1, 60, 2))


def build_hot_state(theme_logret: np.ndarray, market_logret: np.ndarray,
                    breadth: np.ndarray, counts: np.ndarray,
                    window: int = 5, breadth_floor: float = 0.52):
    """Build a causal daily hot-state panel and its validity mask."""
    if theme_logret.shape != breadth.shape or theme_logret.shape != counts.shape:
        raise ValueError("theme returns, breadth, and counts must have matching shapes")
    if market_logret.shape != (theme_logret.shape[0],):
        raise ValueError("market_logret must have one value per date")
    if window < 1 or not 0.0 <= breadth_floor <= 1.0:
        raise ValueError("invalid hot-state window or breadth floor")
    theme_window_return = rolling_sum(theme_logret, window)
    market_window_return = rolling_sum(market_logret[:, None], window)[:, 0]
    breadth_window = rolling_mean(breadth, window)
    valid = (np.isfinite(theme_window_return) &
             np.isfinite(market_window_return[:, None]) &
             np.isfinite(breadth_window) & (counts >= 5))
    state = (valid & (theme_window_return > 0.0) &
             (theme_window_return > market_window_return[:, None]) &
             (breadth_window > breadth_floor))
    return state, valid, theme_window_return, breadth_window


def build_persistence_labels(hot_state: np.ndarray, state_valid: np.ndarray,
                             feature_valid: np.ndarray,
                             horizons: tuple[int, ...]):
    """Create continuation labels and validity masks for each future horizon."""
    if hot_state.shape != state_valid.shape or hot_state.shape != feature_valid.shape:
        raise ValueError("state and feature panels must have matching shapes")
    if not horizons or any(h < 1 for h in horizons):
        raise ValueError("horizons must contain positive values")
    labels, valid_masks = {}, {}
    n_dates = hot_state.shape[0]
    for horizon in horizons:
        target = np.full(hot_state.shape, np.nan, dtype=np.float32)
        valid = np.zeros(hot_state.shape, dtype=bool)
        for t in range(n_dates - horizon):
            window_valid = state_valid[t:t + horizon + 1]
            row_valid = feature_valid[t] & np.all(window_valid, axis=0)
            valid[t] = row_valid
            target[t, row_valid] = (
                hot_state[t, row_valid] &
                np.all(hot_state[t + 1:t + horizon + 1, row_valid], axis=0)
            ).astype(np.float32)
        labels[horizon] = target
        valid_masks[horizon] = valid
    # ``duration >= h`` is a nested event.  The window-quality tests above are
    # deliberately rich and can otherwise produce a long-horizon positive
    # next to a shorter-horizon negative.  Keep the observed labels nested so
    # duration buckets and survival scores have a coherent meaning.
    ordered = sorted(horizons)
    for previous, horizon in zip(ordered, ordered[1:]):
        common = valid_masks[previous] & valid_masks[horizon]
        labels[horizon][common] = (
            labels[horizon][common] * labels[previous][common]).astype(np.float32)
    return labels, valid_masks


def build_sustainable_labels(
    hot_state: np.ndarray,
    state_valid: np.ndarray,
    feature_valid: np.ndarray,
    theme_logret: np.ndarray,
    market_logret: np.ndarray,
    breadth: np.ndarray,
    horizons: tuple[int, ...],
    occupancy_floor: float = 0.50,
    breadth_floor: float = 0.52,
    positive_day_floor: float = 0.45,
    return_floor: float = 0.0,
    excess_floor: float = 0.0,
):
    """Label sustained theme strength over a future window.

    A sustainable theme is already hot at the signal close and, over the
    following horizon, remains hot for most sessions while its cumulative
    return, relative return, average breadth, and positive-day ratio remain
    healthy.  This permits ordinary one- or two-day cooling, which makes the
    target a persistence event rather than a repeated one-day return label.
    All future arrays are used only to construct labels; callers must delay
    those labels until the complete horizon has matured before training.
    """
    shapes = (hot_state.shape, state_valid.shape, feature_valid.shape,
              theme_logret.shape, breadth.shape)
    if len(set(shapes)) != 1:
        raise ValueError("state, feature, return, and breadth panels must match")
    if market_logret.shape != (hot_state.shape[0],):
        raise ValueError("market_logret must have one value per date")
    if not horizons or any(h < 1 for h in horizons):
        raise ValueError("horizons must contain positive values")
    if not 0.0 <= occupancy_floor <= 1.0:
        raise ValueError("occupancy_floor must be between 0 and 1")
    if not 0.0 <= positive_day_floor <= 1.0:
        raise ValueError("positive_day_floor must be between 0 and 1")

    labels, valid_masks = {}, {}
    n_dates = hot_state.shape[0]
    for horizon in horizons:
        target = np.full(hot_state.shape, np.nan, dtype=np.float32)
        valid = np.zeros(hot_state.shape, dtype=bool)
        for t in range(n_dates - horizon):
            future_slice = slice(t + 1, t + horizon + 1)
            future_state_valid = np.all(state_valid[future_slice], axis=0)
            future_returns = theme_logret[future_slice]
            future_breadth = breadth[future_slice]
            future_data_valid = (
                np.all(np.isfinite(future_returns), axis=0) &
                np.all(np.isfinite(future_breadth), axis=0) &
                np.all(np.isfinite(market_logret[future_slice])))
            row_valid = (feature_valid[t] & state_valid[t] &
                         future_state_valid & future_data_valid)
            valid[t] = row_valid

            theme_return = np.sum(future_returns, axis=0)
            market_return = float(np.sum(market_logret[future_slice]))
            relative_return = theme_return - market_return
            hot_occupancy = np.mean(hot_state[future_slice], axis=0)
            mean_breadth = np.mean(future_breadth, axis=0)
            positive_day_ratio = np.mean(future_returns > 0.0, axis=0)
            target[t, row_valid] = (
                hot_state[t, row_valid] &
                (hot_occupancy[row_valid] >= occupancy_floor) &
                (theme_return[row_valid] > return_floor) &
                (relative_return[row_valid] > excess_floor) &
                (mean_breadth[row_valid] > breadth_floor) &
                (positive_day_ratio[row_valid] >= positive_day_floor)
            ).astype(np.float32)
        labels[horizon] = target
        valid_masks[horizon] = valid
    # Duration events must be nested: passing a longer continuation window
    # cannot coexist with failing a shorter one on the same observable row.
    # The sustainable window-quality criteria are not mathematically nested
    # on their own, so enforce the survival semantics explicitly here.
    ordered = sorted(horizons)
    for previous, horizon in zip(ordered, ordered[1:]):
        common = valid_masks[previous] & valid_masks[horizon]
        labels[horizon][common] = (
            labels[horizon][common] * labels[previous][common]).astype(np.float32)
    return labels, valid_masks


def build_episode_persistence_labels(
    hot_state: np.ndarray,
    state_valid: np.ndarray,
    feature_valid: np.ndarray,
    horizons: tuple[int, ...],
    cold_exit_streak: int = 2,
):
    """Label whether an active theme episode survives each horizon.

    An episode exits only after ``cold_exit_streak`` consecutive valid cold
    states. A single cold session is treated as a temporary cooling day. Rows
    whose follow-up becomes invalid before either the exit or horizon are
    right-censored and left unlabeled. Returns and market-relative outcomes do
    not enter this event label.
    """
    if hot_state.shape != state_valid.shape or hot_state.shape != feature_valid.shape:
        raise ValueError("state and feature panels must have matching shapes")
    if not horizons or any(h < 1 for h in horizons):
        raise ValueError("horizons must contain positive values")
    if cold_exit_streak < 1:
        raise ValueError("cold_exit_streak must be positive")

    ordered = tuple(sorted(set(horizons)))
    labels = {h: np.full(hot_state.shape, np.nan, dtype=np.float32) for h in ordered}
    valid_masks = {h: np.zeros(hot_state.shape, dtype=bool) for h in ordered}
    n_dates, n_themes = hot_state.shape

    for t in range(n_dates):
        base = feature_valid[t] & state_valid[t] & hot_state[t]
        if not base.any():
            continue
        active = base.copy()
        cold_count = np.zeros(n_themes, dtype=np.int16)
        exited = np.zeros(n_themes, dtype=bool)
        checkpoint_set = set(ordered)
        for offset in range(1, ordered[-1] + 1):
            day = t + offset
            if day >= n_dates:
                break
            observed = active & state_valid[day]
            active &= state_valid[day]
            warm = observed & hot_state[day]
            cold = observed & ~hot_state[day]
            cold_count[warm] = 0
            cold_count[cold] += 1
            newly_exited = cold & (cold_count >= cold_exit_streak)
            exited |= newly_exited
            active &= ~newly_exited

            # Once an event has ended, every later checkpoint is known to be
            # a failure even if the observation window ends before that
            # checkpoint. Do not discard an observed exit as right-censored.
            if newly_exited.any():
                for horizon in ordered:
                    if horizon >= offset:
                        valid_masks[horizon][t, newly_exited] = True
                        labels[horizon][t, newly_exited] = 0.0

            if offset not in checkpoint_set:
                continue
            # An observed exit resolves the outcome even if later data are
            # unavailable; otherwise the row is valid only if it survived
            # with an uninterrupted valid state path through this checkpoint.
            resolved = exited | active
            valid_masks[offset][t] = base & resolved
            labels[offset][t, valid_masks[offset][t]] = active[
                valid_masks[offset][t]]

    return labels, valid_masks


def duration_buckets_from_labels(labels: dict[int, np.ndarray],
                                 valid_masks: dict[int, np.ndarray],
                                 horizons: tuple[int, ...]) -> np.ndarray:
    """Convert nested duration-event labels into an evaluation bucket."""
    if not horizons:
        raise ValueError("horizons must not be empty")
    first = labels[horizons[0]]
    result = np.full(first.shape, np.nan, dtype=np.float32)
    max_horizon = max(horizons)
    censored = valid_masks[max_horizon]
    result[censored] = 0.0
    for horizon in sorted(horizons):
        mask = censored & valid_masks[horizon] & (labels[horizon] >= 0.5)
        result[mask] = float(horizon)
    return result


def build_duration_features(hot_state: np.ndarray, state_valid: np.ndarray,
                            hot_return: np.ndarray,
                            hot_breadth: np.ndarray) -> np.ndarray:
    """Build causal state-history features for conditional persistence ranking."""
    if hot_state.shape != state_valid.shape or hot_state.shape != hot_return.shape or \
            hot_state.shape != hot_breadth.shape:
        raise ValueError("duration state feature panels must have matching shapes")
    hot_values = np.where(state_valid, hot_state.astype(np.float32), np.nan)
    fractions = [rolling_mean(hot_values, window)
                 for window in (3, 5, 10, 20, 40)]
    streak = np.zeros(hot_state.shape, dtype=np.float32)
    for t in range(hot_state.shape[0]):
        if t:
            streak[t] = np.where(hot_state[t], streak[t - 1] + 1.0, 0.0)
        else:
            streak[t] = hot_state[t].astype(np.float32)
        streak[t, ~state_valid[t]] = np.nan
    previous_hot_return = np.full_like(hot_return, np.nan)
    previous_hot_return[1:] = hot_return[:-1]
    previous_hot_breadth = np.full_like(hot_breadth, np.nan)
    previous_hot_breadth[1:] = hot_breadth[:-1]
    def hot_rank(values: np.ndarray) -> np.ndarray:
        masked = np.where(hot_state & state_valid, values, np.nan)
        return pd.DataFrame(masked).rank(axis=1, pct=True).to_numpy(dtype=np.float32)

    # Relative ranks are calculated only among currently hot themes.  This
    # matches the downstream decision: choose the most sustainable theme from
    # today's hot set, rather than learn to separate hot themes from cold ones.
    return np.stack([
        hot_return,
        hot_breadth,
        streak,
        *fractions,
        hot_return - previous_hot_return,
        hot_breadth - previous_hot_breadth,
        hot_rank(hot_return),
        hot_rank(hot_breadth),
        hot_rank(streak),
    ], axis=2).astype(np.float32)


def build_duration_history_features(
    labels: dict[int, np.ndarray],
    candidate_valid: dict[int, np.ndarray],
    horizons: tuple[int, ...],
    windows: tuple[int, ...] = (21, 63, 126, 252),
) -> np.ndarray:
    """Build causal per-theme historical success-rate features.

    ``matured_rolling_mean`` shifts each outcome by its own horizon before
    rolling, so a signal at t can only see a prior event after that event's
    future window has ended.  These features are intentionally generated
    after labels are built but contain no information from the current or
    future signal row.
    """
    if not horizons or not windows:
        raise ValueError("duration horizons and history windows are required")
    columns = []
    for horizon in horizons:
        for window in windows:
            columns.append(matured_rolling_mean(
                labels[horizon], candidate_valid[horizon], window, horizon))
    return np.stack(columns, axis=2).astype(np.float32)


def load_theme_embedding_features(themes: list[str], path: Path | None) -> np.ndarray:
    """Load static theme embeddings without adding any time-varying data."""
    if path is None:
        return np.empty((len(themes), 0), dtype=np.float32)
    if not path.exists():
        raise FileNotFoundError(f"Theme embedding file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    vectors = {}
    dimensions = set()
    for name, values in raw.items():
        vector = np.asarray(values, dtype=np.float32)
        if vector.ndim != 1 or not vector.size:
            continue
        dimensions.add(int(vector.size))
        vectors[str(name)] = vector
    if len(dimensions) > 1:
        raise ValueError("theme embedding vectors have inconsistent dimensions")
    if not dimensions:
        return np.empty((len(themes), 0), dtype=np.float32)
    dimension = dimensions.pop()
    result = np.full((len(themes), dimension), np.nan, dtype=np.float32)
    for index, theme in enumerate(themes):
        vector = vectors.get(str(theme))
        if vector is not None:
            result[index] = vector
    return result


def build_candidate_state(hot_state: np.ndarray, state_valid: np.ndarray,
                          mode: str) -> np.ndarray:
    """Choose causal signal rows for the conditional persistence task."""
    if hot_state.shape != state_valid.shape:
        raise ValueError("hot state and validity must have matching shapes")
    if mode == "all_hot":
        return hot_state & state_valid
    if mode != "entries":
        raise ValueError(f"unknown candidate mode: {mode}")
    previous_hot = np.zeros_like(hot_state, dtype=bool)
    previous_valid = np.zeros_like(state_valid, dtype=bool)
    previous_hot[1:] = hot_state[:-1]
    previous_valid[1:] = state_valid[:-1]
    return hot_state & state_valid & previous_valid & ~previous_hot


def build_episode_entry_state(hot_state: np.ndarray, state_valid: np.ndarray,
                              cold_exit_streak: int = 2) -> np.ndarray:
    """Mark only the first hot day after a confirmed cold episode exit."""
    if hot_state.shape != state_valid.shape:
        raise ValueError("hot state and validity must have matching shapes")
    if cold_exit_streak < 1:
        raise ValueError("cold_exit_streak must be positive")
    entries = np.zeros(hot_state.shape, dtype=bool)
    cold_run = np.zeros(hot_state.shape[1], dtype=np.int32)
    for t in range(hot_state.shape[0]):
        entries[t] = (hot_state[t] & state_valid[t] &
                      (cold_run >= cold_exit_streak))
        known = state_valid[t]
        cold = known & ~hot_state[t]
        warm = known & hot_state[t]
        cold_run[~known] = 0
        cold_run[warm] = 0
        cold_run[cold] += 1
    return entries


def future_hot_duration(hot_state: np.ndarray, state_valid: np.ndarray,
                        feature_valid: np.ndarray, max_horizon: int) -> np.ndarray:
    """Return future continuation length, censored if max horizon is unavailable."""
    if hot_state.shape != state_valid.shape or hot_state.shape != feature_valid.shape:
        raise ValueError("state and feature panels must have matching shapes")
    duration = np.full(hot_state.shape, np.nan, dtype=np.float32)
    n_dates = hot_state.shape[0]
    for t in range(n_dates - max_horizon):
        future_valid = np.all(state_valid[t + 1:t + max_horizon + 1], axis=0)
        base_valid = feature_valid[t] & state_valid[t] & future_valid
        if not base_valid.any():
            continue
        values = np.zeros(hot_state.shape[1], dtype=np.float32)
        active = base_valid & hot_state[t]
        for day in range(t + 1, t + max_horizon + 1):
            active &= state_valid[day] & hot_state[day]
            values[active] += 1.0
            active &= hot_state[day]
        duration[t, base_valid] = values[base_valid]
    return duration


def validate_duration_horizons(horizons) -> tuple[int, ...]:
    """Normalize duration checkpoints and reject even trading-day values."""
    normalized = tuple(sorted(set(int(h) for h in horizons)))
    if not normalized or normalized[0] < 1:
        raise ValueError("duration horizons must contain positive values")
    if any(h % 2 == 0 for h in normalized):
        raise ValueError("duration evaluation horizons must be odd trading-day values")
    return normalized


def monotone_survival(scores: np.ndarray) -> np.ndarray:
    """Enforce P(duration>=longer) <= P(duration>=shorter) pointwise."""
    scores = np.asarray(scores, dtype=np.float32)
    if scores.ndim != 3:
        raise ValueError("survival scores must be date x theme x horizon")
    # Keep unavailable OOS predictions unavailable.  A raw minimum
    # accumulation propagates an early NaN across every longer horizon, while
    # replacing NaNs would incorrectly manufacture a usable survival score.
    result = scores.copy()
    complete = np.all(np.isfinite(scores), axis=2)
    if complete.any():
        result[complete] = np.minimum.accumulate(scores[complete], axis=1)
    return result


def _binary_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    valid = np.isfinite(labels) & np.isfinite(scores)
    y = labels[valid].astype(np.int8)
    p = scores[valid]
    if not len(y):
        return {"rows": 0, "positive_rate": None, "accuracy": None,
                "precision": None, "recall": None, "f1": None,
                "brier_score": None, "auc": None, "average_precision": None}
    pred = p >= 0.5
    return {
        "rows": int(len(y)), "positive_rate": float(y.mean()),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y, p)),
        "auc": (float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None),
        "average_precision": (float(average_precision_score(y, p))
                              if np.any(y == 1) else None),
    }


def _top1_metrics(labels: np.ndarray, scores: np.ndarray,
                  valid: np.ndarray, outcome_valid: np.ndarray | None = None) -> dict:
    if outcome_valid is None:
        outcome_valid = valid
    selected, selected_scores = [], []
    for t in range(scores.shape[0]):
        # For an evaluation metric, only choose among rows whose future label
        # has matured.  Otherwise an unmatured high score could hide a valid
        # candidate and silently reduce the measured Top-1 sample.
        eligible = valid[t] & outcome_valid[t] & np.isfinite(scores[t])
        if not eligible.any():
            continue
        idx = np.flatnonzero(eligible)
        chosen = idx[int(np.argmax(scores[t, eligible]))]
        if outcome_valid[t, chosen] and np.isfinite(labels[t, chosen]):
            selected.append(float(labels[t, chosen]))
            selected_scores.append(float(scores[t, chosen]))
    if not selected:
        return {"days": 0, "precision": None, "baseline_rate": None,
                "mean_score": None}
    # Compare the selected item with the unconditional rate in the same
    # eligible candidate pool, not with excluded cold/non-entry themes.
    baseline_mask = valid & outcome_valid & np.isfinite(labels)
    return {"days": len(selected), "precision": float(np.mean(selected)),
            "baseline_rate": float(np.mean(labels[baseline_mask])),
            "mean_score": float(np.mean(selected_scores))}


def _continuous_duration_metrics(actual: np.ndarray, predicted: np.ndarray,
                                 years: np.ndarray | None = None) -> dict:
    """Evaluate the realized duration directly, without fixed duration bins."""
    valid = np.isfinite(actual) & np.isfinite(predicted)
    if years is not None:
        valid &= np.asarray(years) >= 0
    if not valid.any():
        return {"rows": 0, "mae_days": None, "median_absolute_error_days": None,
                "spearman_rank_corr": None, "mean_actual_days": None,
                "mean_predicted_days": None}
    y = actual[valid].astype(float)
    p = predicted[valid].astype(float)
    y_rank = pd.Series(y).rank(method="average").to_numpy()
    p_rank = pd.Series(p).rank(method="average").to_numpy()
    y_centered = y_rank - y_rank.mean()
    p_centered = p_rank - p_rank.mean()
    denom = float(np.sqrt(np.sum(y_centered ** 2) * np.sum(p_centered ** 2)))
    corr = float(np.sum(y_centered * p_centered) / denom) if denom else None
    errors = np.abs(p - y)
    return {"rows": int(valid.sum()), "mae_days": float(np.mean(errors)),
            "median_absolute_error_days": float(np.median(errors)),
            "spearman_rank_corr": corr, "mean_actual_days": float(np.mean(y)),
            "mean_predicted_days": float(np.mean(p))}


def run(args):
    horizons = validate_duration_horizons(args.horizons)
    dates, themes, stocks, _, membership, prices, loaded = load_inputs(
        args.price_dir, args.mapping, args.supplement)
    _, features, _, _, feature_valid, panels = aggregate_panel(
        dates, themes, stocks, membership, prices,
        require_market_outperformance=False)
    date_years_all = np.asarray([int(date[:4]) for date in dates], dtype=np.int16)
    cutoff_rows = np.flatnonzero(date_years_all <= args.test_end_year)
    if not len(cutoff_rows):
        raise ValueError("no data available on or before test_end_year")
    data_end = int(cutoff_rows[-1]) + 1
    dates = dates[:data_end]
    features = features[:data_end]
    feature_valid = feature_valid[:data_end]
    panels = {key: (value[:data_end]
                    if isinstance(value, np.ndarray) and value.ndim and
                    value.shape[0] == len(date_years_all) else value)
              for key, value in panels.items()}
    hot_state, state_valid, hot_return, hot_breadth = build_hot_state(
        panels["theme_logret"], panels["market_logret"], panels["breadth"],
        panels["counts"], args.state_window, args.breadth_floor)
    if args.label_mode == "strict":
        labels, label_valid = build_persistence_labels(
            hot_state, state_valid, feature_valid, horizons)
    elif args.label_mode == "episode":
        labels, label_valid = build_episode_persistence_labels(
            hot_state, state_valid, feature_valid, horizons,
            cold_exit_streak=args.cold_exit_streak)
    else:
        labels, label_valid = build_sustainable_labels(
            hot_state, state_valid, feature_valid, panels["theme_logret"],
            panels["market_logret"], panels["breadth"], horizons,
            occupancy_floor=args.occupancy_floor,
            breadth_floor=args.breadth_floor,
            positive_day_floor=args.positive_day_floor,
            return_floor=args.return_floor,
            excess_floor=args.excess_floor)
    # The downstream question is conditional on a theme already being hot at
    # the signal close.  Excluding cold themes prevents the classifier from
    # receiving easy negatives that only teach it to rediscover hot_state.
    if args.label_mode == "episode" and args.candidate_mode == "entries":
        candidate_state = build_episode_entry_state(
            hot_state, state_valid, args.cold_exit_streak)
    else:
        candidate_state = build_candidate_state(
            hot_state, state_valid, args.candidate_mode)
    candidate_valid = {
        horizon: label_valid[horizon] & candidate_state
        for horizon in horizons
    }
    candidate_labels = {
        horizon: np.where(candidate_valid[horizon], labels[horizon], np.nan)
        for horizon in horizons
    }
    true_duration = duration_buckets_from_labels(labels, label_valid, horizons)

    selected_names = feature_names_for_profile(args.feature_profile)
    feature_indices = np.asarray(
        [FEATURE_NAMES.index(name) for name in selected_names], dtype=np.int32)
    n_dates, n_themes, _ = features.shape
    selected_features = features.reshape(-1, features.shape[2])[:, feature_indices]
    duration_features = build_duration_features(
        hot_state, state_valid, hot_return, hot_breadth)
    duration_history_features = build_duration_history_features(
        labels, candidate_valid, horizons)
    theme_embedding = load_theme_embedding_features(
        themes, args.theme_embedding)
    flat_feature_blocks = [
        selected_features,
        duration_features.reshape(-1, duration_features.shape[2]),
        duration_history_features.reshape(-1, duration_history_features.shape[2]),
    ]
    if theme_embedding.shape[1]:
        theme_embedding_features = np.broadcast_to(
            theme_embedding[None, :, :],
            (n_dates, n_themes, theme_embedding.shape[1]))
        flat_feature_blocks.append(
            theme_embedding_features.reshape(-1, theme_embedding_features.shape[2]))
    flat_x = np.concatenate(flat_feature_blocks, axis=1)
    # Historical success-rate columns are intentionally allowed to be NaN at
    # the beginning of their lookback/maturity period; LightGBM routes those
    # values through its missing-value branch.  Only point-in-time base and
    # state-history features determine whether a row can be scored.
    base_feature_matrix_valid = (
        feature_valid.reshape(-1) &
        np.all(np.isfinite(duration_features.reshape(-1, duration_features.shape[2])), axis=1)
    )
    feature_matrix_valid = base_feature_matrix_valid.reshape(n_dates, n_themes)
    execution_valid = candidate_state & feature_valid & feature_matrix_valid
    date_years = np.asarray([int(date[:4]) for date in dates])
    predictions = np.full((n_dates, n_themes, len(horizons)), np.nan, dtype=np.float32)
    folds = []
    for h_idx, horizon in enumerate(horizons):
        flat_y = candidate_labels[horizon].reshape(-1)
        flat_valid = candidate_valid[horizon].reshape(-1)
        for year in range(args.test_start_year, args.test_end_year + 1):
            test_days = np.flatnonzero(date_years == year)
            if not len(test_days):
                continue
            train_days = matured_train_days(int(test_days[0]), horizon)
            if args.training_stride > 1:
                train_days = train_days[::args.training_stride]
            train_idx = (train_days[:, None] * n_themes +
                         np.arange(n_themes, dtype=np.int32)[None, :]).ravel()
            train_mask = (flat_valid[train_idx] &
                          base_feature_matrix_valid[train_idx] &
                          np.isfinite(flat_y[train_idx]))
            train_idx = train_idx[train_mask]
            test_idx = (test_days[:, None] * n_themes +
                        np.arange(n_themes, dtype=np.int32)[None, :]).ravel()
            test_mask = execution_valid.reshape(-1)[test_idx]
            test_idx = test_idx[test_mask]
            if len(train_idx) < args.min_train_rows or not len(test_idx) or \
                    len(np.unique(flat_y[train_idx])) < 2:
                folds.append({"year": int(year), "horizon": int(horizon),
                              "status": "insufficient_training",
                              "train_rows": int(len(train_idx))})
                continue
            if args.model == "ranker":
                from lightgbm import LGBMRanker
                train_groups = ranking_group_sizes(train_idx, n_themes)
                group_ends = np.cumsum(train_groups)
                group_starts = np.r_[0, group_ends[:-1]]
                keep_groups = train_groups >= 2
                if not keep_groups.any():
                    folds.append({"year": int(year), "horizon": int(horizon),
                                  "status": "insufficient_groups",
                                  "train_rows": int(len(train_idx))})
                    continue
                group_mask = np.zeros(len(train_idx), dtype=bool)
                for start, end, keep in zip(group_starts, group_ends, keep_groups):
                    group_mask[start:end] = keep
                train_idx = train_idx[group_mask]
                train_groups = train_groups[keep_groups]
                model = LGBMRanker(
                    objective="lambdarank", label_gain=[0, 1],
                    n_estimators=args.max_iter,
                    learning_rate=args.learning_rate, num_leaves=args.num_leaves,
                    min_child_samples=args.min_child_samples,
                    reg_lambda=args.reg_lambda, reg_alpha=args.reg_alpha,
                    colsample_bytree=0.9, subsample=0.85, subsample_freq=1,
                    max_bin=63, random_state=42, n_jobs=-1, verbosity=-1)
                model.fit(flat_x[train_idx], flat_y[train_idx].astype(np.int8),
                          group=train_groups)
                scores = model.predict(flat_x[test_idx]).astype(np.float32)
            else:
                from lightgbm import LGBMClassifier
                model = LGBMClassifier(
                    objective="binary", n_estimators=args.max_iter,
                    learning_rate=args.learning_rate, num_leaves=args.num_leaves,
                    min_child_samples=args.min_child_samples,
                    reg_lambda=args.reg_lambda, reg_alpha=args.reg_alpha,
                    colsample_bytree=0.9, subsample=0.85, subsample_freq=1,
                    max_bin=63, random_state=42, n_jobs=-1, verbosity=-1)
                model.fit(flat_x[train_idx], flat_y[train_idx].astype(np.int8))
                scores = model.predict_proba(flat_x[test_idx])[:, 1].astype(np.float32)
            predictions[:, :, h_idx].reshape(-1)[test_idx] = scores
            fold_labels = candidate_labels[horizon][test_days]
            fold_scores = predictions[test_days, :, h_idx]
            fold_valid = candidate_valid[horizon][test_days]
            fold = {"year": int(year), "horizon": int(horizon), "status": "ok",
                    "train_rows": int(len(train_idx)),
                    "test_rows": int(len(test_idx)),
                    "metrics": _binary_metrics(fold_labels, fold_scores),
                    "top1": _top1_metrics(
                        fold_labels, fold_scores, execution_valid[test_days],
                        fold_valid)}
            folds.append(fold)
            print(f"duration h={horizon} {year}: trained {len(train_idx):,}, "
                  f"predicted {len(test_idx):,}", flush=True)

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    score_rows = []
    evaluation_rows = []
    years = np.repeat(date_years, n_themes)
    for h_idx, horizon in enumerate(horizons):
        flat_labels = candidate_labels[horizon].reshape(-1)
        flat_scores = predictions[:, :, h_idx].reshape(-1)
        metrics = _binary_metrics(flat_labels, flat_scores)
        metrics["horizon"] = int(horizon)
        metrics["top1"] = _top1_metrics(candidate_labels[horizon],
                                         predictions[:, :, h_idx],
                                         execution_valid,
                                         candidate_valid[horizon])
        metrics["segments"] = {
            "development_2019_2023": _binary_metrics(
                flat_labels[years <= 2023], flat_scores[years <= 2023]),
            "validation_2024_2025": _binary_metrics(
                flat_labels[(years >= 2024) & (years <= 2025)],
                flat_scores[(years >= 2024) & (years <= 2025)]),
        }
        dev_dates = (date_years >= 2019) & (date_years <= 2023)
        val_dates = (date_years >= 2024) & (date_years <= 2025)
        metrics["segments"]["development_2019_2023"]["top1"] = _top1_metrics(
            candidate_labels[horizon][dev_dates], predictions[dev_dates, :, h_idx],
            execution_valid[dev_dates], candidate_valid[horizon][dev_dates])
        metrics["segments"]["validation_2024_2025"]["top1"] = _top1_metrics(
            candidate_labels[horizon][val_dates], predictions[val_dates, :, h_idx],
            execution_valid[val_dates], candidate_valid[horizon][val_dates])
        metric_rows.append(metrics)
        threshold_rows = fixed_development_quantile_sweep(
            flat_labels, flat_scores, years, development_end_year=2023)
        pd.DataFrame(threshold_rows).to_csv(
            output / f"fixed_development_threshold_h{horizon}.csv",
            index=False, encoding="utf-8-sig")
        rows_t, rows_j = np.where(np.isfinite(predictions[:, :, h_idx]))
        score_rows.extend({"date": dates[t], "theme": themes[j],
                           "horizon": int(horizon), "score": float(predictions[t, j, h_idx]),
                           }
                          for t, j in zip(rows_t, rows_j))
        label_t, label_j = np.where(
            np.isfinite(predictions[:, :, h_idx]) &
            np.isfinite(candidate_labels[horizon]))
        evaluation_rows.extend({
            "date": dates[t], "theme": themes[j], "horizon": int(horizon),
            "score": float(predictions[t, j, h_idx]),
            "label": float(candidate_labels[horizon][t, j]),
        } for t, j in zip(label_t, label_j))
    pd.DataFrame(metric_rows).to_json(
        output / "duration_metrics.json", orient="records", force_ascii=False, indent=2)
    pd.DataFrame(score_rows).to_csv(
        output / "duration_oos_scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(evaluation_rows).to_csv(
        output / "duration_oos_evaluation.csv", index=False, encoding="utf-8-sig")

    survival_scores = monotone_survival(predictions)
    predicted_duration = np.full((n_dates, n_themes), np.nan, dtype=np.float32)
    has_prediction = np.any(np.isfinite(survival_scores), axis=2)
    predicted_duration[has_prediction] = 0.0
    for h_idx, horizon in enumerate(horizons):
        predicted_duration[survival_scores[:, :, h_idx] >= 0.5] = horizon
    duration_valid = np.isfinite(true_duration) & np.isfinite(predicted_duration)
    odd_checkpoint_duration_mae = (
        float(np.mean(np.abs(predicted_duration[duration_valid] -
                            true_duration[duration_valid])))
        if duration_valid.any() else None)
    summary = {
        "data": {"start": dates[0], "end": dates[-1], "trading_days": len(dates),
                 "static_themes": len(themes), "static_stocks": len(stocks),
                 "stocks_with_price_files": loaded,
                 "mapping_assumption": "current KPL membership treated as fixed historically"},
        "target_definition": {
            "hot_state": "theme 5-session return > 0, beats market 5-session return, and 5-session positive breadth > configured floor",
            "label_mode": args.label_mode,
            "continuation": (
                "strict: hot state at signal close and hot state on every next h session"
                if args.label_mode == "strict" else
                "episode: hot at signal close; event ends after configured consecutive valid cold states; one cold day is tolerated; invalid follow-up is right-censored"
                if args.label_mode == "episode" else
                "sustainable: hot at signal close; future hot-state occupancy, cumulative return, relative return, average breadth, and positive-day ratio all pass configured floors"
            ),
            "state_window": args.state_window, "breadth_floor": args.breadth_floor,
            "candidate_mode": args.candidate_mode,
            "occupancy_floor": args.occupancy_floor,
            "positive_day_floor": args.positive_day_floor,
            "cold_exit_streak": (args.cold_exit_streak
                                 if args.label_mode == "episode" else None),
            "return_floor": args.return_floor,
            "excess_floor": args.excess_floor,
            "horizons": list(horizons),
            "odd_checkpoint_duration_mae": odd_checkpoint_duration_mae,
            "duration_estimate_note": (
                "discrete odd-checkpoint lower-bound estimate, not exact realized duration MAE"),
            "uses_future_for_features": False,
        },
        "feature_profile": args.feature_profile,
        "model": args.model,
        "duration_feature_count": int(duration_features.shape[2]),
        "duration_history_feature_count": int(duration_history_features.shape[2]),
        "theme_embedding_dimension": int(theme_embedding.shape[1]),
        "metrics_by_horizon": metric_rows,
        "walk_forward_folds": folds,
        "limitations": [
            "Current KPL membership is frozen historically; point-in-time constituent snapshots are unavailable.",
            "Hot-state definition is an explicit research label, not an external official KPL heat score.",
            "2026 must be run separately as final backtest and is not used for model or threshold selection.",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--price-dir", type=Path, default=Path(r"D:\tool\dataset\csv_data"))
    parser.add_argument("--mapping", type=Path,
                        default=Path(r"D:\tool\dataset\kpl_all_sector_stocks_details.csv"))
    parser.add_argument("--supplement", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-start-year", type=int, default=2019)
    parser.add_argument("--test-end-year", type=int, default=2025)
    parser.add_argument("--horizons", type=int, nargs="+", default=list(DEFAULT_DURATION_HORIZONS))
    parser.add_argument("--state-window", type=int, default=5)
    parser.add_argument("--breadth-floor", type=float, default=0.52)
    parser.add_argument("--label-mode", choices=("episode", "sustainable", "strict"),
                        default="sustainable")
    parser.add_argument("--cold-exit-streak", type=int, default=2)
    parser.add_argument("--occupancy-floor", type=float, default=0.50)
    parser.add_argument("--positive-day-floor", type=float, default=0.45)
    parser.add_argument("--return-floor", type=float, default=0.0)
    parser.add_argument("--excess-floor", type=float, default=0.0)
    parser.add_argument("--feature-profile", choices=("core", "market", "history", "market_history", "expanded"),
                        default="core")
    parser.add_argument("--theme-embedding", type=Path, default=None)
    parser.add_argument("--candidate-mode", choices=("all_hot", "entries"),
                        default="all_hot")
    parser.add_argument("--model", choices=("classifier", "ranker"), default="classifier")
    parser.add_argument("--training-stride", type=int, default=1)
    parser.add_argument("--min-train-rows", type=int, default=5000)
    parser.add_argument("--max-iter", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--num-leaves", type=int, default=15)
    parser.add_argument("--min-child-samples", type=int, default=100)
    parser.add_argument("--reg-lambda", type=float, default=5.0)
    parser.add_argument("--reg-alpha", type=float, default=0.1)
    run(parser.parse_args())
