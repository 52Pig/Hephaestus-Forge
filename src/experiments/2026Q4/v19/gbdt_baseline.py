"""Bounded-memory tree baseline for V19 numeric features."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from streaming_mlp import date_arrays, date_is_valid


def load_dates(right: Path, dates: list[str], max_zero_ratio: float):
    for date in dates:
        if date_is_valid(right, date, max_zero_ratio):
            yield date_arrays(right, date)


def evaluate(model, right: Path, dates: list[str], args: argparse.Namespace) -> dict:
    ics, top_returns = [], []
    for x, y in load_dates(right, dates, args.max_zero_ratio):
        score = model.predict(x)
        corr = spearmanr(score, y).statistic
        if np.isfinite(corr):
            ics.append(float(corr))
        k = min(args.top_k, len(y))
        top_returns.append(float(np.mean(y[np.argpartition(score, -k)[-k:]])))
    return {"dates": len(ics), "avg_daily_ic": float(np.mean(ics)) if ics else None,
            "positive_ic_ratio": float(np.mean(np.asarray(ics) > 0)) if ics else None,
            "avg_top_return": float(np.mean(top_returns)) if top_returns else None}


def main(args: argparse.Namespace) -> None:
    train_right = Path(args.train_cache) / "right"
    val_right = Path(args.val_cache) / "right"
    train_dates = sorted(p.name.split("_", 1)[0] for p in train_right.glob("*_log_return.npy"))
    val_dates = sorted(p.name.split("_", 1)[0] for p in val_right.glob("*_log_return.npy"))
    if args.max_train_dates:
        train_dates = train_dates[-args.max_train_dates:]
    if args.max_val_dates:
        val_dates = val_dates[:args.max_val_dates]
    train_x, train_y = [], []
    for x, y in load_dates(train_right, train_dates, args.max_zero_ratio):
        train_x.append(x)
        train_y.append(y)
    if not train_x:
        raise RuntimeError("no valid training dates")
    x_train = np.concatenate(train_x, axis=0)
    y_train = np.concatenate(train_y, axis=0)
    model = HistGradientBoostingRegressor(max_iter=args.max_iter, max_depth=args.max_depth,
                                          learning_rate=args.learning_rate,
                                          l2_regularization=args.l2, random_state=args.seed)
    model.fit(x_train, y_train)
    result = {"train": evaluate(model, train_right, train_dates[-min(20, len(train_dates)):], args),
              "validation": evaluate(model, val_right, val_dates, args),
              "train_rows": int(len(y_train))}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-cache", default="recall/top10_exploration/data/binary_cache_train_v9")
    parser.add_argument("--val-cache", default="recall/top10_exploration/data/binary_cache_val_v9")
    parser.add_argument("--max-train-dates", type=int, default=60)
    parser.add_argument("--max-val-dates", type=int, default=30)
    parser.add_argument("--max-zero-ratio", type=float, default=0.5)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="artifacts/outputs/v19_gbdt_baseline.json")
    main(parser.parse_args())
