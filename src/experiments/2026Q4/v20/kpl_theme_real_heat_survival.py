"""Discrete-time survival model for real KPL heat episodes.

An episode is active while a theme remains in the downloaded KPL heat Top-K.
One cold session is tolerated; the episode exits after two consecutive cold
sessions. The model is trained on 2024 and evaluated chronologically on 2025.
All reported horizons are odd trading-session counts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from kpl_theme_real_heat_walkforward import (
    _daily_topk_metrics,
    build_features,
    load_snapshot_panel,
    odd_horizons,
)


def build_hot_state(observed: np.ndarray, heat_pct: np.ndarray,
                    top_k: int) -> np.ndarray:
    if observed.shape != heat_pct.shape or top_k < 1:
        raise ValueError("invalid real heat panel or top_k")
    count = observed.sum(axis=1).astype(np.float32)
    rank_cut = np.maximum(1.0, np.minimum(float(top_k), count))
    rank_percentile_cut = 1.0 - (rank_cut - 1.0) / np.maximum(count, 1.0)
    return observed & (heat_pct >= rank_percentile_cut[:, None])


def build_episode_entries(hot_state: np.ndarray,
                          cold_exit_streak: int = 2) -> np.ndarray:
    if hot_state.ndim != 2 or cold_exit_streak < 1:
        raise ValueError("hot_state must be 2D and cold_exit_streak positive")
    entries = np.zeros_like(hot_state)
    active = np.zeros(hot_state.shape[1], dtype=bool)
    cold_run = np.zeros(hot_state.shape[1], dtype=np.int16)
    for day in range(hot_state.shape[0]):
        current_hot = hot_state[day]
        new_entries = current_hot & ~active
        entries[day] = new_entries
        active |= new_entries
        cold_run[current_hot] = 0
        cold_run[active & ~current_hot] += 1
        exited = active & (cold_run >= cold_exit_streak)
        active[exited] = False
        cold_run[exited] = 0
    return entries


def build_episode_risk_set(signal_features: np.ndarray,
                           hot_state: np.ndarray,
                           entries: np.ndarray,
                           max_followup: int,
                           cold_exit_streak: int = 2):
    if signal_features.shape[:2] != hot_state.shape or entries.shape != hot_state.shape:
        raise ValueError("risk-set panels must share date x theme dimensions")
    if max_followup < 1 or max_followup % 2 == 0 or cold_exit_streak < 1:
        raise ValueError("max_followup must be a positive odd number")
    x_rows, y_rows, signal_days = [], [], []
    event_days, event_themes = np.where(entries)
    for day, theme in zip(event_days, event_themes):
        base = signal_features[day, theme]
        if not np.all(np.isfinite(base)):
            continue
        cold_run = 0
        for elapsed in range(1, max_followup + 1):
            future = int(day + elapsed)
            if future >= hot_state.shape[0]:
                break
            if hot_state[future, theme]:
                cold_run = 0
                event = 0
            else:
                cold_run += 1
                event = int(cold_run >= cold_exit_streak)
            x_rows.append(np.r_[base, elapsed, np.log1p(elapsed),
                                elapsed / max_followup])
            y_rows.append(event)
            signal_days.append(int(day))
            if event:
                break
    if not x_rows:
        width = signal_features.shape[2] + 3
        return np.empty((0, width), dtype=np.float32), np.empty(0, dtype=np.int8), np.empty(0, dtype=np.int32)
    return (np.asarray(x_rows, dtype=np.float32),
            np.asarray(y_rows, dtype=np.int8),
            np.asarray(signal_days, dtype=np.int32))


def survival_from_hazard(hazard: np.ndarray) -> np.ndarray:
    hazard = np.asarray(hazard, dtype=np.float64)
    if hazard.ndim != 2 or np.any(~np.isfinite(hazard)) or np.any((hazard < 0) | (hazard > 1)):
        raise ValueError("hazard must be finite and in [0, 1]")
    return np.cumprod(1.0 - hazard, axis=1).astype(np.float32)


def build_episode_targets(hot_state: np.ndarray, entries: np.ndarray,
                          horizons: list[int], cold_exit_streak: int = 2):
    targets, valid = {}, {}
    n_days, n_themes = hot_state.shape
    for horizon in horizons:
        y = np.full((n_days, n_themes), np.nan, dtype=np.float32)
        available = np.zeros((n_days, n_themes), dtype=bool)
        for day, theme in zip(*np.where(entries)):
            end = day + horizon
            if end >= n_days:
                continue
            cold_run = 0
            alive = True
            for future in range(day + 1, end + 1):
                if hot_state[future, theme]:
                    cold_run = 0
                else:
                    cold_run += 1
                    if cold_run >= cold_exit_streak:
                        alive = False
                        break
            y[day, theme] = float(alive)
            available[day, theme] = True
        targets[horizon] = y
        valid[horizon] = available
    return targets, valid


def evaluate_episode_scores(y: np.ndarray, score: np.ndarray,
                            eligible: np.ndarray):
    result = _daily_topk_metrics(y, score, eligible, k=1)
    result["candidate_rows"] = int(np.sum(eligible & np.isfinite(y) & np.isfinite(score)))
    return result


def run(args):
    horizons = odd_horizons(args.horizons)
    max_followup = max(max(horizons), args.max_followup)
    if max_followup % 2 == 0:
        raise ValueError("max_followup must be odd")
    data_source = getattr(args, "data_dirs", args.data)
    dates, codes, observed, heat_pct, change_pct, flow_pct, years = load_snapshot_panel(data_source)
    features, feature_names = build_features(observed, heat_pct, change_pct, flow_pct)
    hot_state = build_hot_state(observed, heat_pct, args.top_k)
    entries = build_episode_entries(hot_state, args.cold_exit_streak)
    targets, target_valid = build_episode_targets(hot_state, entries, horizons,
                                                   args.cold_exit_streak)
    test_year = args.test_year
    test_days = np.flatnonzero(years == test_year)
    if not len(test_days):
        raise ValueError("test year is not present in downloaded snapshots")
    first_test = int(test_days[0])
    train_days = np.flatnonzero((years >= args.train_start_year) & (years < test_year))
    train_entries = entries.copy()
    train_entries[first_test - max_followup:] = False
    train_x, train_y, signal_days = build_episode_risk_set(
        features, hot_state, train_entries, max_followup, args.cold_exit_streak)
    if len(train_y) < args.min_train_rows or len(np.unique(train_y)) < 2:
        raise ValueError("insufficient real-heat risk-set training data")

    test_entry_days, test_themes = np.where(entries & (years[:, None] == test_year))
    base = features[test_entry_days, test_themes]
    elapsed = np.arange(1, max_followup + 1, dtype=np.float32)
    time_features = np.column_stack([
        elapsed, np.log1p(elapsed), elapsed / max_followup,
    ])
    test_x = np.concatenate([
        np.repeat(base, max_followup, axis=0),
        np.tile(time_features, (len(base), 1)),
    ], axis=1)

    model = LGBMClassifier(
        objective="binary", n_estimators=args.n_estimators,
        learning_rate=0.03, num_leaves=15, min_child_samples=80,
        reg_lambda=5.0, reg_alpha=0.2, colsample_bytree=0.85,
        subsample=0.85, subsample_freq=1, max_bin=63,
        class_weight="balanced", random_state=42, n_jobs=-1, verbosity=-1,
    )
    feature_columns = feature_names + ["elapsed", "log_elapsed", "elapsed_fraction"]
    train_x = pd.DataFrame(train_x, columns=feature_columns)
    test_x = pd.DataFrame(test_x, columns=feature_columns)
    model.fit(train_x, train_y)
    class_one = int(np.flatnonzero(model.classes_ == 1)[0])
    hazards = model.predict_proba(test_x)[:, class_one].reshape(
        len(base), max_followup)
    survival = survival_from_hazard(hazards)

    results = []
    score_rows = []
    for horizon in horizons:
        h_idx = horizon - 1
        score_panel = np.full((len(dates), len(codes)), np.nan, dtype=np.float32)
        score_panel[test_entry_days, test_themes] = survival[:, h_idx]
        eligible = np.zeros_like(entries)
        eligible[test_entry_days, test_themes] = target_valid[horizon][test_entry_days, test_themes]
        model_metrics = evaluate_episode_scores(
            targets[horizon], score_panel, eligible)
        current_panel = np.where(entries, heat_pct, np.nan)
        current_metrics = evaluate_episode_scores(
            targets[horizon], current_panel, eligible)
        trailing = np.full_like(current_panel, np.nan)
        heat_mean = pd.DataFrame(heat_pct).rolling(5, min_periods=5).mean().to_numpy()
        trailing[entries] = heat_mean[entries]
        trailing_metrics = evaluate_episode_scores(
            targets[horizon], trailing, eligible)
        results.extend([
            {"horizon": horizon, "method": "survival_lightgbm", **model_metrics},
            {"horizon": horizon, "method": "current_heat_rank", **current_metrics},
            {"horizon": horizon, "method": "trailing_5d_heat", **trailing_metrics},
        ])
        for day, theme, prob in zip(test_entry_days, test_themes, survival[:, h_idx]):
            if target_valid[horizon][day, theme]:
                score_rows.append({
                    "date": dates[day], "theme_code": codes[theme],
                    "horizon": horizon, "survival_probability": float(prob),
                    "heat_percentile": float(heat_pct[day, theme]),
                    "label": int(targets[horizon][day, theme]),
                })
        print(f"h={horizon}: survival top1="
              f"{model_metrics['top1_precision']:.4f}; current heat="
              f"{current_metrics['top1_precision']:.4f}; trailing5="
              f"{trailing_metrics['top1_precision']:.4f}", flush=True)

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(score_rows).to_csv(output / "oos_scores.csv", index=False, encoding="utf-8-sig")
    summary = {
        "data_dir": ([str(path.resolve()) for path in data_source]
                      if isinstance(data_source, list) else str(data_source.resolve())),
        "first_snapshot": str(dates[0]),
        "last_snapshot": str(dates[-1]), "snapshot_days": len(dates),
        "theme_codes": len(codes), "train_years": [args.train_start_year, test_year - 1],
        "test_year": test_year, "top_k": args.top_k,
        "cold_exit_streak": args.cold_exit_streak,
        "horizons_odd_trading_sessions": horizons,
        "max_followup_odd": max_followup,
        "train_entries": int(train_entries.sum()),
        "train_risk_rows": int(len(train_y)),
        "train_exit_events": int(train_y.sum()),
        "test_entries": int(len(test_entry_days)),
        "features": feature_names,
        "metrics": results,
        "notes": [
            "Hot state is the downloaded API ranking Top-K, not a price proxy.",
            "Two consecutive cold sessions end an episode; one cold session is tolerated.",
            "Training entries are purged by max_followup before the 2025 boundary.",
            "No 2026 data is loaded or used.",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--backtest-data", type=Path, nargs="+", default=[])
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/outputs/kpl_theme_real_heat_survival_odd_2024_2025"))
    parser.add_argument("--train-start-year", type=int, default=2024)
    parser.add_argument("--test-year", type=int, default=2025)
    parser.add_argument("--horizons", type=int, nargs="+", default=[3, 5, 7, 9, 11, 13, 15])
    parser.add_argument("--max-followup", type=int, default=31)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--cold-exit-streak", type=int, default=2)
    parser.add_argument("--n-estimators", type=int, default=240)
    parser.add_argument("--min-train-rows", type=int, default=500)
    args = parser.parse_args()
    args.data_dirs = [args.data, *args.backtest_data]
    run(args)
