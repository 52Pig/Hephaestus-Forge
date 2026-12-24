"""Discrete-time survival model for causal KPL-proxy hot-state episodes.

The local archive does not contain historical daily KPL heat scores, so this
experiment explicitly uses the price/breadth hot-state proxy. It predicts the
time until two consecutive cold states, tolerating one cold session. All 2026
rows are excluded from fitting and evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from kpl_theme_duration_walkforward import (
    _binary_metrics,
    _top1_metrics,
    build_duration_features,
    build_episode_entry_state,
    build_episode_persistence_labels,
    build_hot_state,
    validate_duration_horizons,
)
from kpl_theme_ml_walkforward import (
    FEATURE_NAMES,
    aggregate_panel,
    feature_names_for_profile,
    fixed_development_quantile_sweep,
    load_inputs,
)


def build_episode_risk_set(signal_features: np.ndarray,
                           hot_state: np.ndarray,
                           state_valid: np.ndarray,
                           candidates: np.ndarray,
                           max_followup: int,
                           cold_exit_streak: int = 2):
    """Expand each hot-entry event into at-risk day rows.

    The event indicator is one only on the day the configured cold streak is
    completed. Invalid future states censor that event; no artificial negative
    label is added after a data gap.
    """
    if signal_features.shape[:2] != hot_state.shape or \
            hot_state.shape != state_valid.shape or hot_state.shape != candidates.shape:
        raise ValueError("risk-set panels must share date x theme dimensions")
    if max_followup < 1 or cold_exit_streak < 1:
        raise ValueError("follow-up and cold exit streak must be positive")

    x_rows, y_rows, signal_rows = [], [], []
    event_dates, event_themes = np.where(candidates)
    for t, theme_idx in zip(event_dates, event_themes):
        base = signal_features[t, theme_idx]
        cold_run = 0
        for elapsed in range(1, max_followup + 1):
            future_day = int(t + elapsed)
            if future_day >= hot_state.shape[0] or not state_valid[future_day, theme_idx]:
                break
            if hot_state[future_day, theme_idx]:
                cold_run = 0
                event = 0
            else:
                cold_run += 1
                event = int(cold_run >= cold_exit_streak)

            time_features = np.asarray(
                [elapsed, np.log1p(elapsed), elapsed / max_followup],
                dtype=np.float32)
            x_rows.append(np.r_[base, time_features])
            y_rows.append(event)
            signal_rows.append(int(t))
            if event:
                break

    if not x_rows:
        return (np.empty((0, signal_features.shape[2] + 3), dtype=np.float32),
                np.empty(0, dtype=np.int8), np.empty(0, dtype=np.int32))
    return (np.asarray(x_rows, dtype=np.float32),
            np.asarray(y_rows, dtype=np.int8),
            np.asarray(signal_rows, dtype=np.int32))


def survival_from_hazard(hazard: np.ndarray) -> np.ndarray:
    """Convert conditional daily exit hazards into a monotone survival curve."""
    hazard = np.asarray(hazard, dtype=np.float64)
    if hazard.ndim != 2 or np.any(~np.isfinite(hazard)) or \
            np.any((hazard < 0) | (hazard > 1)):
        raise ValueError("hazard must be a finite event x day matrix in [0, 1]")
    return np.cumprod(1.0 - hazard, axis=1).astype(np.float32)


def _signal_matrix(features: np.ndarray, duration_features: np.ndarray,
                   profile: str) -> np.ndarray:
    names = feature_names_for_profile(profile)
    indices = np.asarray([FEATURE_NAMES.index(name) for name in names], dtype=np.int32)
    selected = features[:, :, indices]
    return np.concatenate([selected, duration_features], axis=2).astype(np.float32)


def run(args):
    horizons = validate_duration_horizons(args.horizons)
    max_followup = max(horizons)
    dates, themes, stocks, _, membership, prices, loaded = load_inputs(
        args.price_dir, args.mapping, args.supplement)
    _, features, _, _, feature_valid, panels = aggregate_panel(
        dates, themes, stocks, membership, prices,
        require_market_outperformance=False)
    hot_state, state_valid, hot_return, hot_breadth = build_hot_state(
        panels["theme_logret"], panels["market_logret"], panels["breadth"],
        panels["counts"], args.state_window, args.breadth_floor)

    # 2026 is held out entirely. In particular, late-2025 labels are censored
    # at the last 2025 session instead of borrowing 2026 outcomes.
    years_all = np.asarray([int(date[:4]) for date in dates], dtype=np.int16)
    eligible_days = np.flatnonzero(years_all <= args.test_end_year)
    if not len(eligible_days):
        raise ValueError("no dates available before test_end_year")
    end = int(eligible_days[-1]) + 1
    dates = dates[:end]
    years = years_all[:end]
    features = features[:end]
    feature_valid = feature_valid[:end]
    hot_state = hot_state[:end]
    state_valid = state_valid[:end]
    hot_return = hot_return[:end]
    hot_breadth = hot_breadth[:end]

    duration_features = build_duration_features(
        hot_state, state_valid, hot_return, hot_breadth)
    signal_features = _signal_matrix(features, duration_features, args.feature_profile)
    candidates = build_episode_entry_state(
        hot_state, state_valid, cold_exit_streak=args.cold_exit_streak)
    execution_valid = (candidates & feature_valid &
                       np.all(np.isfinite(duration_features), axis=2))
    candidates &= execution_valid

    labels, label_valid = build_episode_persistence_labels(
        hot_state, state_valid, feature_valid, horizons,
        cold_exit_streak=args.cold_exit_streak)
    predictions = np.full((len(dates), len(themes), len(horizons)), np.nan,
                          dtype=np.float32)
    daily_rmst = np.full((len(dates), len(themes)), np.nan, dtype=np.float32)
    folds = []

    for year in range(args.test_start_year, args.test_end_year + 1):
        test_days = np.flatnonzero(years == year)
        if not len(test_days):
            continue
        first_test = int(test_days[0])
        # Purge every training event whose maximum follow-up could overlap the
        # test year; no target information crosses the fold boundary.
        train_events = candidates.copy()
        train_events[first_test - max_followup:] = False
        train_x, train_y, train_signal_days = build_episode_risk_set(
            signal_features, hot_state, state_valid, train_events,
            max_followup, args.cold_exit_streak)
        if args.training_stride > 1 and len(train_signal_days):
            keep = (train_signal_days % args.training_stride) == 0
            train_x, train_y = train_x[keep], train_y[keep]

        test_t, test_j = np.where(candidates[test_days])
        test_t = test_days[test_t]
        test_features = signal_features[test_t, test_j]
        test_x = np.concatenate([
            np.repeat(test_features, max_followup, axis=0),
            np.tile(np.column_stack([
                np.arange(1, max_followup + 1, dtype=np.float32),
                np.log1p(np.arange(1, max_followup + 1, dtype=np.float32)),
                np.arange(1, max_followup + 1, dtype=np.float32) / max_followup,
            ]), (len(test_t), 1)),
        ], axis=1)

        if (len(train_y) < args.min_train_rows or not len(test_t) or
                len(np.unique(train_y)) < 2):
            folds.append({"year": year, "status": "insufficient_training",
                          "train_risk_rows": int(len(train_y)),
                          "train_exit_events": int(train_y.sum())})
            continue

        from lightgbm import LGBMClassifier
        model = LGBMClassifier(
            objective="binary", n_estimators=args.max_iter,
            learning_rate=args.learning_rate, num_leaves=args.num_leaves,
            min_child_samples=args.min_child_samples,
            reg_lambda=args.reg_lambda, reg_alpha=args.reg_alpha,
            colsample_bytree=0.9, subsample=0.85, subsample_freq=1,
            max_bin=63, random_state=42, n_jobs=-1, verbosity=-1)
        model.fit(train_x, train_y)
        class_one = int(np.flatnonzero(model.classes_ == 1)[0])
        hazards = model.predict_proba(test_x)[:, class_one].reshape(
            len(test_t), max_followup)
        survival = survival_from_hazard(hazards)
        daily_rmst[test_t, test_j] = np.sum(survival, axis=1)
        for h_idx, horizon in enumerate(horizons):
            predictions[test_t, test_j, h_idx] = survival[:, horizon - 1]

        fold_metrics = {}
        for h_idx, horizon in enumerate(horizons):
            fold_labels = labels[horizon][test_days]
            fold_scores = predictions[test_days, :, h_idx]
            fold_metrics[str(horizon)] = {
                "binary": _binary_metrics(fold_labels, fold_scores),
                "top1": _top1_metrics(
                    fold_labels, fold_scores, execution_valid[test_days],
                    label_valid[horizon][test_days]),
            }
        folds.append({"year": year, "status": "ok",
                      "train_risk_rows": int(len(train_y)),
                      "train_exit_events": int(train_y.sum()),
                      "test_entry_events": int(len(test_t)),
                      "metrics_by_odd_day": fold_metrics})
        print(f"hazard {year}: risk rows {len(train_y):,}, "
              f"entries {len(test_t):,}", flush=True)

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    score_rows = []
    evaluation_rows = []
    for h_idx, horizon in enumerate(horizons):
        outcome = labels[horizon]
        score = predictions[:, :, h_idx]
        row = _binary_metrics(outcome, score)
        row["horizon"] = horizon
        row["top1"] = _top1_metrics(outcome, score, execution_valid,
                                    label_valid[horizon])
        dev_mask = np.broadcast_to(
            ((years >= 2019) & (years <= 2023))[:, None], outcome.shape)
        val_mask = np.broadcast_to(
            ((years >= 2024) & (years <= 2025))[:, None], outcome.shape)
        row["segments"] = {
            "development_2019_2023": _binary_metrics(outcome[dev_mask], score[dev_mask]),
            "validation_2024_2025": _binary_metrics(outcome[val_mask], score[val_mask]),
        }
        for name, mask in (("development_2019_2023", (years >= 2019) & (years <= 2023)),
                           ("validation_2024_2025", (years >= 2024) & (years <= 2025))):
            row["segments"][name]["top1"] = _top1_metrics(
                outcome[mask], score[mask], execution_valid[mask],
                label_valid[horizon][mask])
        metric_rows.append(row)

        years_flat = np.repeat(years, len(themes))
        threshold_rows = fixed_development_quantile_sweep(
            outcome.ravel(), score.ravel(), years_flat,
            development_end_year=2023)
        pd.DataFrame(threshold_rows).to_csv(
            output / f"fixed_development_threshold_h{horizon}.csv",
            index=False, encoding="utf-8-sig")

        ts, js = np.where(np.isfinite(score))
        score_rows.extend({"date": dates[t], "theme": themes[j],
                           "horizon": horizon, "survival_probability": float(score[t, j]),
                           "predicted_rmst_days": float(daily_rmst[t, j])}
                          for t, j in zip(ts, js))
        et, ej = np.where(np.isfinite(score) & np.isfinite(outcome))
        evaluation_rows.extend({"date": dates[t], "theme": themes[j],
                                "horizon": horizon,
                                "survival_probability": float(score[t, j]),
                                "survived": int(outcome[t, j])}
                               for t, j in zip(et, ej))

    pd.DataFrame(metric_rows).to_json(
        output / "survival_metrics.json", orient="records", force_ascii=False, indent=2)
    pd.DataFrame(score_rows).to_csv(
        output / "survival_oos_scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(evaluation_rows).to_csv(
        output / "survival_oos_evaluation.csv", index=False, encoding="utf-8-sig")
    summary = {
        "data": {"start": dates[0], "end": dates[-1], "trading_days": len(dates),
                 "static_themes": len(themes), "static_stocks": len(stocks),
                 "stocks_with_price_files": loaded,
                 "historical_kpl_heat_available": False,
                 "mapping_assumption": "current KPL membership treated as fixed historically"},
        "target": {"type": "time_to_event", "proxy_hot_state":
                   "trailing theme return > 0, beats market, and breadth exceeds floor",
                   "event": f"{args.cold_exit_streak} consecutive valid cold states; one cold day tolerated",
                   "right_censoring": "invalid states and end of 2025 are censored; 2026 excluded",
                   "odd_day_evaluation": list(horizons)},
        "model": "pooled discrete-time LightGBM hazard; one model per walk-forward year",
        "feature_profile": args.feature_profile,
        "uses_future_for_features": False,
        "metrics_by_odd_day": metric_rows,
        "walk_forward_folds": folds,
        "limitations": [
            "No historical daily KPL heat series was present locally; this is a price/breadth proxy experiment.",
            "Current KPL membership is frozen historically; this is not point-in-time constituent data.",
            "2024-2025 have been reused in prior research iterations and are not a pristine holdout.",
            "2026 is excluded from fitting, feature selection, and evaluation.",
            "Predicted RMST is restricted to the maximum evaluated follow-up; it is not exact uncensored duration MAE.",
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
    parser.add_argument("--horizons", type=int, nargs="+",
                        default=list(range(3, 60, 2)))
    parser.add_argument("--state-window", type=int, default=5)
    parser.add_argument("--breadth-floor", type=float, default=0.52)
    parser.add_argument("--cold-exit-streak", type=int, default=2)
    parser.add_argument("--feature-profile", choices=("core", "market", "history", "market_history", "expanded"),
                        default="expanded")
    parser.add_argument("--training-stride", type=int, default=2)
    parser.add_argument("--min-train-rows", type=int, default=3000)
    parser.add_argument("--max-iter", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--num-leaves", type=int, default=15)
    parser.add_argument("--min-child-samples", type=int, default=100)
    parser.add_argument("--reg-lambda", type=float, default=5.0)
    parser.add_argument("--reg-alpha", type=float, default=0.1)
    run(parser.parse_args())
