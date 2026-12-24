"""Walk-forward prediction from downloaded KPL historical heat snapshots.

The target is whether a theme remains in the API's daily Top-K heat ranking
after an odd number of trading sessions. Training uses 2024 snapshots only;
2025 is a chronological validation period and 2026 is not loaded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def odd_horizons(values: list[int]) -> list[int]:
    horizons = sorted(set(int(value) for value in values))
    if not horizons or any(value < 1 or value % 2 == 0 for value in horizons):
        raise ValueError("all horizons must be positive odd trading-session counts")
    return horizons


def load_snapshot_panel(data_dir: Path | list[Path]):
    """Load API fields and align every observed theme code across sessions."""
    rows = []
    data_dirs = [data_dir] if isinstance(data_dir, Path) else list(data_dir)
    for root in data_dirs:
        manifest = pd.read_csv(root / "manifest.csv", dtype={"date": str})
        successful = set(manifest.loc[manifest.status == "ok", "date"].astype(str))
        for path in sorted((root / "days").glob("*.json")):
            day = path.stem
            if day not in successful:
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            for record in payload.get("records", []):
                if not isinstance(record, list) or len(record) < 7:
                    raise ValueError(f"malformed historical heat row: {path.name}")
                try:
                    rows.append({
                        "date": day,
                        "theme_code": str(record[0]),
                        "theme_name": str(record[1]).strip(),
                        "heat": float(record[2]),
                        "change_pct": float(record[3]),
                        "flow": float(record[6]),
                    })
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"non-numeric API field in {path.name}") from exc
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"no successful snapshots found in {data_dir}")
    if frame.duplicated(["date", "theme_code"]).any():
        raise ValueError("duplicate date/theme code rows in downloaded snapshots")
    dates = np.asarray(sorted(frame.date.unique()), dtype=str)
    codes = np.asarray(sorted(frame.theme_code.unique()), dtype=str)
    index = pd.MultiIndex.from_product([dates, codes], names=["date", "theme_code"])
    aligned = frame.set_index(["date", "theme_code"]).reindex(index)
    shape = (len(dates), len(codes))

    def matrix(column: str) -> np.ndarray:
        return aligned[column].to_numpy(dtype=np.float32).reshape(shape)

    heat, change, flow = matrix("heat"), matrix("change_pct"), matrix("flow")
    observed = np.isfinite(heat)
    # Daily cross-sectional percentiles keep score scales comparable over time.
    heat_pct = _cross_sectional_percentile(heat)
    flow_pct = _cross_sectional_percentile(flow)
    change_clipped = np.clip(change, -30.0, 30.0)
    dates_year = np.asarray([int(day[:4]) for day in dates], dtype=np.int16)
    return dates, codes, observed, heat_pct, change_clipped, flow_pct, dates_year


def _cross_sectional_percentile(values: np.ndarray) -> np.ndarray:
    frame = pd.DataFrame(values)
    # Pandas' ascending percentile is highest-is-largest.
    return frame.rank(axis=1, pct=True, method="average").to_numpy(dtype=np.float32)


def build_features(observed: np.ndarray, heat_pct: np.ndarray,
                   change_pct: np.ndarray, flow_pct: np.ndarray):
    """Build causal heat-level, persistence, breadth and flow predictors."""
    n_days, n_themes = heat_pct.shape
    columns = []
    names = []

    def add(name: str, values: np.ndarray):
        columns.append(np.asarray(values, dtype=np.float32).reshape(n_days, n_themes))
        names.append(name)

    add("heat_pct", heat_pct)
    add("change_pct", change_pct)
    add("flow_pct", flow_pct)
    add("observed", observed.astype(np.float32))

    for lag in (1, 3, 5, 9):
        for name, values in (("heat", heat_pct), ("change", change_pct), ("flow", flow_pct)):
            shifted = np.full_like(values, np.nan)
            shifted[lag:] = values[:-lag]
            add(f"{name}_lag{lag}", shifted)

    for window in (3, 5, 9):
        heat_mean = pd.DataFrame(heat_pct).rolling(window, min_periods=window).mean().to_numpy()
        change_mean = pd.DataFrame(change_pct).rolling(window, min_periods=window).mean().to_numpy()
        flow_mean = pd.DataFrame(flow_pct).rolling(window, min_periods=window).mean().to_numpy()
        heat_std = pd.DataFrame(heat_pct).rolling(window, min_periods=window).std(ddof=0).to_numpy()
        add(f"heat_mean{window}", heat_mean)
        add(f"change_mean{window}", change_mean)
        add(f"flow_mean{window}", flow_mean)
        add(f"heat_std{window}", heat_std)
        top = (heat_pct >= (1.0 - 20.0 / np.maximum(observed.sum(axis=1), 1))[:, None]) & observed
        top_rate = pd.DataFrame(top.astype(np.float32)).rolling(
            window, min_periods=window).mean().to_numpy()
        add(f"top20_rate{window}", top_rate)

    feature_panel = np.stack(columns, axis=2)
    # Inactive codes on a signal date cannot be selected, but preserving the
    # row with missing predictors makes the candidate universe explicit.
    feature_panel[~observed] = np.nan
    return feature_panel, names


def build_targets(observed: np.ndarray, heat_pct: np.ndarray,
                  horizons: list[int], top_k: int,
                  target_mode: str = "endpoint", persistence_threshold: float = 0.6):
    if target_mode not in {"endpoint", "window_fraction"}:
        raise ValueError("target_mode must be endpoint or window_fraction")
    if not 0.0 < persistence_threshold <= 1.0:
        raise ValueError("persistence_threshold must be in (0, 1]")
    n_days, _ = heat_pct.shape
    rank = np.full_like(heat_pct, np.inf, dtype=np.float32)
    for day in range(n_days):
        valid = observed[day]
        count = int(valid.sum())
        if count:
            # Rank percentiles are already cross-sectionally ordered. Top-K
            # is recovered from the observed universe size for each snapshot.
            rank[day, valid] = (1.0 - heat_pct[day, valid]) * count + 1.0
    targets, valid_targets = {}, {}
    for horizon in horizons:
        y = np.full_like(heat_pct, np.nan, dtype=np.float32)
        valid = np.zeros_like(observed)
        # The window contains exactly `horizon` future sessions; signal day is
        # excluded. Any missing theme snapshot inside the window invalidates
        # that candidate label rather than silently treating missing as cold.
        for day in range(n_days - horizon):
            window_observed = observed[day + 1:day + horizon + 1]
            if not window_observed.any(axis=1).all():
                continue
            candidates = observed[day]
            future_hot = rank[day + 1:day + horizon + 1] <= top_k
            if target_mode == "endpoint":
                labels = future_hot[-1].astype(np.float32)
            else:
                active_days = window_observed.sum(axis=0)
                hot_days = (future_hot & window_observed).sum(axis=0)
                labels = (hot_days / np.maximum(active_days, 1)
                          >= persistence_threshold).astype(np.float32)
            y[day, candidates] = labels[candidates]
            valid[day, candidates] = True
        targets[horizon] = y
        valid_targets[horizon] = valid
    return rank, targets, valid_targets


def _daily_topk_metrics(y: np.ndarray, score: np.ndarray,
                        eligible: np.ndarray, k: int):
    precisions, top1_hits, recalls, daily_positive = [], [], [], []
    for day in range(y.shape[0]):
        keep = eligible[day] & np.isfinite(y[day]) & np.isfinite(score[day])
        indices = np.flatnonzero(keep)
        if not len(indices):
            continue
        order = indices[np.argsort(score[day, indices], kind="stable")[-min(k, len(indices)):]]
        precisions.append(float(np.mean(y[day, order])))
        positives = float(np.sum(y[day, indices]))
        if positives > 0:
            recalls.append(float(np.sum(y[day, order]) / positives))
        best = indices[int(np.argmax(score[day, indices]))]
        top1_hits.append(float(y[day, best]))
        daily_positive.append(float(np.mean(y[day, indices])))
    mean_precision = float(np.mean(precisions)) if precisions else None
    mean_prevalence = float(np.mean(daily_positive)) if daily_positive else None
    return {
        "days": len(precisions),
        "precision_at_k": mean_precision,
        "recall_at_k": float(np.mean(recalls)) if recalls else None,
        "top1_precision": float(np.mean(top1_hits)) if top1_hits else None,
        "prevalence": mean_prevalence,
        "lift_at_k": (mean_precision / mean_prevalence
                      if mean_precision is not None and mean_prevalence else None),
    }


def evaluate_scores(y: np.ndarray, score: np.ndarray,
                    eligible: np.ndarray, k: int):
    mask = eligible & np.isfinite(y) & np.isfinite(score)
    labels, predictions = y[mask].astype(np.int8), score[mask]
    result = _daily_topk_metrics(y, score, eligible, k)
    result.update({"rows": int(len(labels)), "positives": int(labels.sum())})
    if len(np.unique(labels)) == 2:
        result["auc"] = float(roc_auc_score(labels, predictions))
        result["average_precision"] = float(average_precision_score(labels, predictions))
        bounded = np.clip(predictions, 0.0, 1.0)
        result["brier"] = float(brier_score_loss(labels, bounded))
    else:
        result.update({"auc": None, "average_precision": None, "brier": None})
    return result


def walk_forward_prediction_groups(dates: np.ndarray, test_days: np.ndarray,
                                   frequency: str = "monthly") -> list[np.ndarray]:
    """Group OOS sessions by refit cadence without crossing calendar periods."""
    if frequency == "daily":
        return [np.asarray([day], dtype=np.int32) for day in test_days]
    if frequency != "monthly":
        raise ValueError("refit_frequency must be daily or monthly")
    groups: dict[str, list[int]] = {}
    for day in test_days:
        groups.setdefault(str(dates[day])[:6], []).append(int(day))
    return [np.asarray(groups[key], dtype=np.int32) for key in sorted(groups)]


def run(args):
    horizons = odd_horizons(args.horizons)
    data_source = getattr(args, "data_dirs", args.data)
    dates, codes, observed, heat_pct, change_pct, flow_pct, years = load_snapshot_panel(data_source)
    features, feature_names = build_features(observed, heat_pct, change_pct, flow_pct)
    target_mode = getattr(args, "target_mode", "endpoint")
    persistence_threshold = getattr(args, "persistence_threshold", 0.6)
    _, targets, target_valid = build_targets(
        observed, heat_pct, horizons, args.top_k,
        target_mode=target_mode,
        persistence_threshold=persistence_threshold)
    n_days, n_themes = observed.shape
    test_day_indices = np.flatnonzero(years == args.test_year)
    if not len(test_day_indices):
        raise ValueError("test year is not present in downloaded snapshots")
    train_days = np.flatnonzero((years >= args.train_start_year) & (years < args.test_year))
    test_days = test_day_indices
    if not len(train_days):
        raise ValueError("missing chronological train or test period")

    from lightgbm import LGBMClassifier

    all_profiles = {
        "full": np.arange(len(feature_names), dtype=np.int32),
        "no_change": np.asarray([
            idx for idx, name in enumerate(feature_names)
            if name != "change_pct" and not name.startswith("change_")
        ], dtype=np.int32),
        "no_flow": np.asarray([
            idx for idx, name in enumerate(feature_names)
            if name != "flow_pct" and not name.startswith("flow_")
        ], dtype=np.int32),
        "heat_only": np.asarray([
            idx for idx, name in enumerate(feature_names)
            if name == "observed" or name == "heat_pct"
            or name.startswith("heat_") or name.startswith("top20_rate")
        ], dtype=np.int32),
    }
    selected_profiles = getattr(args, "profiles", ["full", "no_change", "no_flow", "heat_only"])
    unknown_profiles = set(selected_profiles) - set(all_profiles)
    if unknown_profiles:
        raise ValueError(f"unknown feature profiles: {sorted(unknown_profiles)}")
    profiles = {name: all_profiles[name] for name in selected_profiles}
    refit_frequency = getattr(args, "refit_frequency", "monthly")
    prediction_groups = walk_forward_prediction_groups(
        dates, test_days, refit_frequency)
    results = []
    scores_out = []
    for horizon in horizons:
        y = targets[horizon]
        valid = target_valid[horizon]
        test_rows = np.zeros_like(valid)
        test_rows[test_days] = valid[test_days]
        heat_baseline = np.where(observed, heat_pct, np.nan)
        rank_metrics = evaluate_scores(y, heat_baseline, test_rows, args.top_k)
        heat_history = pd.DataFrame(np.nan_to_num(heat_pct, nan=0.0))
        history_mean5 = heat_history.rolling(5, min_periods=5).mean().to_numpy()
        persistence_baseline = np.where(observed, history_mean5, np.nan)
        persistence_metrics = evaluate_scores(y, persistence_baseline, test_rows, args.top_k)
        for profile_name, selected in profiles.items():
            selected_names = [feature_names[idx] for idx in selected]
            probabilities = np.full((n_days, n_themes), np.nan, dtype=np.float32)
            training_row_counts = []
            for prediction_group in prediction_groups:
                prediction_day = int(prediction_group[0])
                # A label is trainable only if its entire future horizon has
                # matured before the prediction snapshot.
                matured_days = train_days[train_days + horizon < prediction_day]
                train_mask = np.zeros(n_days, dtype=bool)
                train_mask[matured_days] = True
                train_rows = train_mask[:, None] & valid
                train_positions = np.where(train_rows)
                group_mask = np.zeros(n_days, dtype=bool)
                group_mask[prediction_group] = True
                predict_positions = np.where(group_mask[:, None] & observed)
                y_train = y[train_rows].astype(np.int8)
                if len(y_train) < 500 or len(np.unique(y_train)) < 2:
                    continue
                x_train = pd.DataFrame(features[train_rows][:, selected],
                                       columns=selected_names)
                x_predict = pd.DataFrame(features[predict_positions][:, selected],
                                         columns=selected_names)
                model = LGBMClassifier(
                    objective="binary", n_estimators=args.n_estimators,
                    learning_rate=0.03, num_leaves=15, max_depth=-1,
                    min_child_samples=80, reg_lambda=5.0, reg_alpha=0.2,
                    colsample_bytree=0.85, subsample=0.85, subsample_freq=1,
                    max_bin=63, class_weight="balanced", random_state=42,
                    n_jobs=-1, verbosity=-1,
                )
                model.fit(x_train, y_train)
                probabilities[predict_positions] = model.predict_proba(x_predict)[:, 1]
                training_row_counts.append(len(y_train))
            model_metrics = evaluate_scores(y, probabilities, test_rows, args.top_k)
            results.append({"horizon": horizon,
                            "method": "lightgbm_" + profile_name,
                            "feature_count": int(len(selected)),
                            "min_training_rows": (min(training_row_counts)
                                                   if training_row_counts else 0),
                            "max_training_rows": (max(training_row_counts)
                                                   if training_row_counts else 0),
                            "prediction_fits": len(training_row_counts),
                            **model_metrics})
            if profile_name == selected_profiles[0]:
                for day in test_days:
                    for theme_idx in np.flatnonzero(observed[day]):
                        probability = probabilities[day, theme_idx]
                        if not np.isfinite(probability):
                            continue
                        scores_out.append({
                            "date": dates[day], "theme_code": codes[theme_idx],
                            "heat_percentile": float(heat_pct[day, theme_idx]),
                            "model_probability": float(probability),
                            "label": (int(y[day, theme_idx])
                                      if valid[day, theme_idx] else None),
                            "label_valid": bool(valid[day, theme_idx]),
                            "horizon": horizon,
                        })
                print(f"h={horizon} [{profile_name}]: P@{args.top_k}="
                      f"{model_metrics['precision_at_k']:.4f}; current heat="
                      f"{rank_metrics['precision_at_k']:.4f}; trailing5="
                      f"{persistence_metrics['precision_at_k']:.4f}; "
                        f"fits={len(training_row_counts)}; train_rows="
                        f"{min(training_row_counts) if training_row_counts else 0:,}-"
                        f"{max(training_row_counts) if training_row_counts else 0:,}", flush=True)
        results.extend([
            {"horizon": horizon, "method": "current_heat_rank", **rank_metrics},
            {"horizon": horizon, "method": "trailing_5d_heat", **persistence_metrics},
        ])

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    metrics_frame = pd.DataFrame(results)
    metrics_frame.to_csv(output / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(scores_out).to_csv(
        output / "oos_scores.csv", index=False, encoding="utf-8-sig")
    summary = {
        "data_dir": ([str(path.resolve()) for path in data_source]
                      if isinstance(data_source, list) else str(data_source.resolve())),
        "first_snapshot": str(dates[0]), "last_snapshot": str(dates[-1]),
        "snapshot_days": int(n_days), "theme_codes": int(n_themes),
        "train_years": [args.train_start_year, args.test_year - 1],
        "test_year": args.test_year,
        "train_snapshot_days": int(len(train_days)),
        "test_snapshot_days": int(len(test_days)),
        "walk_forward_refit": f"{refit_frequency}; each fit uses only prior rows with matured labels",
        "horizons_odd_trading_sessions": horizons,
        "top_k_definition": args.top_k,
        "target_mode": target_mode,
        "persistence_threshold": (persistence_threshold
                                   if target_mode == "window_fraction" else None),
        "api_fields_used": {"heat": "record[2]", "change_pct": "record[3]",
                             "flow": "record[6]"},
        "features": feature_names,
        "feature_profiles_evaluated": selected_profiles,
        "metrics": results,
        "notes": [
            "Each model fit uses only prior rows whose full label horizon has matured; fitted model is held until next refit group.",
            "Scores are emitted for all test snapshots; labels are marked invalid until the full horizon matures.",
            "Top-K is an observed API ranking label; absent future codes count as not Top-K.",
            "Static company/theme mapping is not used because name coverage is low and historically non-point-in-time.",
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
                        default=Path("artifacts/outputs/kpl_theme_real_heat_walkforward_odd_2024_2025"))
    parser.add_argument("--train-start-year", type=int, default=2024)
    parser.add_argument("--test-year", type=int, default=2025)
    parser.add_argument("--horizons", type=int, nargs="+",
                        default=[3, 5, 7, 9, 11, 13, 15])
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--target-mode", choices=("endpoint", "window_fraction"),
                        default="endpoint")
    parser.add_argument("--persistence-threshold", type=float, default=0.6,
                        help="minimum fraction of observed future sessions in Top-K")
    parser.add_argument("--refit-frequency", choices=("daily", "monthly"),
                        default="monthly")
    parser.add_argument("--n-estimators", type=int, default=240)
    parser.add_argument("--profiles", nargs="+",
                        choices=("full", "no_change", "no_flow", "heat_only"),
                        default=["full", "no_change", "no_flow", "heat_only"])
    args = parser.parse_args()
    args.data_dirs = [args.data, *args.backtest_data]
    run(args)
