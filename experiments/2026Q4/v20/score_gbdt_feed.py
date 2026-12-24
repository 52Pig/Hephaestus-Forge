"""Train on past tradable labels and emit point-in-time test scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from gbdt_tradable_labels import collect, date_features, evaluate


def score_year(cache: Path, train_years: set[str], validation_year: str,
               test_year: str, output: Path, horizon: int = 10,
               lookback: int = 20, max_rows: int = 2000, embargo: int = 10) -> dict:
    dates = sorted(json.loads((cache / "dates.json").read_text(encoding="utf-8")))
    validation_start = next((i for i, date in enumerate(dates) if date[:4] == validation_year), len(dates))
    test_start = next((i for i, date in enumerate(dates) if date[:4] == test_year), len(dates))
    train_end = max(lookback, validation_start - embargo - horizon)
    validation_end = max(lookback, test_start - embargo - horizon)
    train_x, train_y = collect(cache, dates, train_years, horizon, lookback, max_rows, train_end)
    validation_x, validation_y = collect(cache, dates, {validation_year}, horizon, lookback, max_rows, validation_end)
    model = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=15,
                                          learning_rate=0.05, l2_regularization=1.0,
                                          random_state=42)
    model.fit(np.concatenate((train_x, validation_x)), np.concatenate((train_y, validation_y)))
    dates = sorted(json.loads((cache / "dates.json").read_text(encoding="utf-8")))
    test_metrics = evaluate(model, cache, dates, test_year, horizon, lookback, max_rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    days = 0
    with output.open("w", encoding="utf-8") as target:
        for index in range(lookback, len(dates) - 1):
            if dates[index][:4] != test_year:
                continue
            codes, features, _ = date_features(cache, dates, index, lookback)
            if not len(codes):
                continue
            scores = model.predict(features)
            target.write(json.dumps({"date": dates[index], "codes": codes,
                                     "scores": scores.tolist()}, ensure_ascii=False) + "\n")
            days += 1
    return {"days": days, "train_rows": int(len(train_y)),
            "validation_rows": int(len(validation_y)), "test_year": test_year,
            "output": str(output), "embargo_days": embargo,
            "test_metrics": test_metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--train-years", nargs="+", default=["2017", "2018", "2019"])
    parser.add_argument("--validation-year", default="2020")
    parser.add_argument("--test-year", default="2021")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--max-rows", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score_year(args.cache, set(args.train_years), args.validation_year,
                                args.test_year, args.output, args.horizon, 20, args.max_rows, 10),
                     ensure_ascii=False, indent=2))
