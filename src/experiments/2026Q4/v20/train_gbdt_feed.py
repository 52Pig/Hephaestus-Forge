"""Run a bounded GBDT smoke experiment from an execution feed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


def load_year(path: Path, year: str):
    features, targets = [], []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not row["date"].startswith(year):
                continue
            feature_values = row.get("features", {})
            for position, (code, score) in enumerate(zip(row["codes"], row["scores"])):
                bar = row["bars"].get(code, {})
                open_price, close_price = float(bar.get("open", 0)), float(bar.get("close", 0))
                if np.isfinite(score) and open_price > 0 and close_price > 0:
                    vector = [float(score)]
                    for name in ("momentum", "volatility", "liquidity", "return_5", "return_10"):
                        values = feature_values.get(name, [])
                        vector.append(float(values[position]) if position < len(values) else 0.0)
                    features.append(vector)
                    targets.append(close_price / open_price - 1.0)
    return np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("feed", type=Path)
    parser.add_argument("--train-year", default="2019")
    parser.add_argument("--test-year", default="2020")
    args = parser.parse_args()
    train_x, train_y = load_year(args.feed, args.train_year)
    test_x, test_y = load_year(args.feed, args.test_year)
    if not len(train_y) or not len(test_y):
        raise RuntimeError("selected years contain no valid rows")
    model = HistGradientBoostingRegressor(max_iter=50, max_leaf_nodes=15,
                                          learning_rate=0.05, l2_regularization=1.0,
                                          random_state=42)
    model.fit(train_x, train_y)
    prediction = model.predict(test_x)
    corr = float(np.corrcoef(np.argsort(np.argsort(prediction)), test_y)[0, 1])
    print(json.dumps({"train_rows": len(train_y), "test_rows": len(test_y),
                      "test_rank_ic": corr}, ensure_ascii=False))


if __name__ == "__main__":
    main()
