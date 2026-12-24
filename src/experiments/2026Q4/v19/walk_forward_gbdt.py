"""Walk-forward GBDT evaluation with bounded date windows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from gbdt_baseline import evaluate, load_dates


def main(args: argparse.Namespace) -> None:
    train_right = Path(args.train_cache) / "right"
    val_right = Path(args.val_cache) / "right"
    all_train = sorted({p.name.split("_", 1)[0] for p in train_right.glob("*_log_return.npy")})
    all_val = sorted({p.name.split("_", 1)[0] for p in val_right.glob("*_log_return.npy")})
    windows = []
    for start in range(0, max(0, len(all_val) - args.test_days + 1), args.step_days):
        test_dates = all_val[start:start + args.test_days]
        if len(test_dates) < args.test_days:
            break
        train_dates = all_train[-args.train_days:]
        x_parts, y_parts = [], []
        for x, y in load_dates(train_right, train_dates, args.max_zero_ratio):
            x_parts.append(x)
            y_parts.append(y)
        if not x_parts:
            continue
        x_train = np.concatenate(x_parts, axis=0)
        y_train = np.concatenate(y_parts, axis=0)
        model = HistGradientBoostingRegressor(max_iter=args.max_iter, max_depth=args.max_depth,
                                              learning_rate=args.learning_rate,
                                              l2_regularization=args.l2, random_state=args.seed)
        model.fit(x_train, y_train)
        metrics = evaluate(model, val_right, test_dates, args)
        metrics.update({"test_start": test_dates[0], "test_end": test_dates[-1],
                        "train_start": train_dates[0], "train_end": train_dates[-1]})
        windows.append(metrics)
        print(json.dumps(metrics, ensure_ascii=False))
    result = {"windows": windows, "window_count": len(windows)}
    if windows:
        result["mean_ic"] = float(np.mean([w["avg_daily_ic"] for w in windows if w["avg_daily_ic"] is not None]))
        result["positive_window_ratio"] = float(np.mean([w["avg_daily_ic"] > 0 for w in windows]))
        result["mean_top_return"] = float(np.mean([w["avg_top_return"] for w in windows if w["avg_top_return"] is not None]))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-cache", default="recall/top10_exploration/data/binary_cache_train_v9")
    parser.add_argument("--val-cache", default="recall/top10_exploration/data/binary_cache_val_v9")
    parser.add_argument("--train-days", type=int, default=252)
    parser.add_argument("--test-days", type=int, default=21)
    parser.add_argument("--step-days", type=int, default=21)
    parser.add_argument("--max-zero-ratio", type=float, default=0.5)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="artifacts/outputs/v19_walk_forward_gbdt.json")
    main(parser.parse_args())
