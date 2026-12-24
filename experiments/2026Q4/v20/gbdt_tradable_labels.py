"""Train a bounded GBDT on point-in-time features and tradable labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


def _codes(cache: Path, date: str) -> list[str]:
    return json.loads((cache / f"{date}_codes.json").read_text(encoding="utf-8"))


def _arrays(cache: Path, field: str, date: str) -> np.ndarray:
    return np.asarray(np.load(cache / field / f"{date}.npy", mmap_mode="r"), dtype=np.float64)


def date_features(cache: Path, dates: list[str], index: int, lookback: int) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Build point-in-time features without opening a future date."""
    signal_date = dates[index]
    codes = _codes(cache, signal_date)
    current = _arrays(cache, "close", signal_date)
    close_5 = _arrays(cache, "close", dates[index - min(5, lookback)])
    close_10 = _arrays(cache, "close", dates[index - min(10, lookback)])
    close_old = _arrays(cache, "close", dates[index - lookback])
    volume = _arrays(cache, "open_volume", signal_date)
    old_map = {str(code): float(value) for code, value in zip(_codes(cache, dates[index - lookback]), close_old)}
    short_map = {str(code): float(value) for code, value in zip(_codes(cache, dates[index - min(5, lookback)]), close_5)}
    medium_map = {str(code): float(value) for code, value in zip(_codes(cache, dates[index - min(10, lookback)]), close_10)}
    valid_codes, rows, prices = [], [], []
    for code, price, volume_value in zip(codes, current, volume):
        code_key = str(code)
        base, base_5, base_10 = old_map.get(code_key), short_map.get(code_key), medium_map.get(code_key)
        raw_values = (price, volume_value, base, base_5, base_10)
        if any(value is None for value in raw_values) or not all(np.isfinite(value) for value in raw_values):
            continue
        if price <= 0 or volume_value <= 0 or base <= 0 or base_5 <= 0 or base_10 <= 0:
            continue
        return_5, return_10, return_20 = price / base_5 - 1.0, price / base_10 - 1.0, price / base - 1.0
        valid_codes.append(code)
        prices.append(float(price))
        rows.append([return_5, return_10, return_20, abs(return_20), np.log1p(price * volume_value)])
    return valid_codes, np.asarray(rows, dtype=np.float32), np.asarray(prices, dtype=np.float64)


def date_samples(cache: Path, dates: list[str], index: int, horizon: int,
                 lookback: int, max_rows: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Build one date without reading any observation after the label horizon."""
    signal_date = dates[index]
    next_date = dates[index + 1]
    exit_date = dates[index + horizon]
    codes, feature_rows, prices = date_features(cache, dates, index, lookback)
    next_codes = _codes(cache, next_date)
    exit_codes = _codes(cache, exit_date)
    next_open = _arrays(cache, "open", next_date)
    next_volume = _arrays(cache, "open_volume", next_date)
    next_limit_up = _arrays(cache, "limit_up", next_date)
    # The portfolio exits at the horizon day's opening auction. The label must
    # use the same executable price, rather than that day's closing price.
    exit_open = _arrays(cache, "open", exit_date)
    exit_limit_down = _arrays(cache, "limit_down", exit_date)
    maps = [{str(code): float(value) for code, value in zip(values_codes, values)}
            for values_codes, values in ((next_codes, next_open), (next_codes, next_volume),
                                         (next_codes, next_limit_up), (exit_codes, exit_open),
                                         (exit_codes, exit_limit_down))]
    rows, labels = [], []
    for row, (code, price, feature_row) in enumerate(zip(codes, prices, feature_rows)):
        code_key = str(code)
        buy_price, volume, limit_up, sell_price, limit_down = [mapping.get(code_key, np.nan) for mapping in maps]
        raw_values = (price, buy_price, volume, sell_price)
        if any(value is None for value in raw_values) or not all(np.isfinite(value) for value in raw_values):
            continue
        if buy_price <= 0 or volume <= 0 or sell_price <= 0:
            continue
        if (limit_up > 0 and buy_price >= limit_up) or (limit_down > 0 and sell_price <= limit_down):
            continue
        label = sell_price / buy_price - 1.0 - 0.0024
        rows.append(feature_row)
        labels.append(label)
    if len(rows) > max_rows:
        rng = np.random.default_rng(seed + index)
        selected = np.sort(rng.choice(len(rows), max_rows, replace=False))
        rows = [rows[i] for i in selected]
        labels = [labels[i] for i in selected]
    return np.asarray(rows, dtype=np.float32), np.asarray(labels, dtype=np.float32)


def collect(cache: Path, dates: list[str], year_set: set[str], horizon: int,
            lookback: int, max_rows: int, end_index: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    features, labels = [], []
    upper = min(len(dates) - horizon, end_index) if end_index is not None else len(dates) - horizon
    for index in range(lookback, upper):
        if dates[index][:4] not in year_set:
            continue
        x, y = date_samples(cache, dates, index, horizon, lookback, max_rows)
        if len(y):
            features.append(x)
            labels.append(y)
    if not labels:
        raise RuntimeError(f"no valid samples for years {sorted(year_set)}")
    return np.concatenate(features), np.concatenate(labels)


def evaluate(model, cache: Path, dates: list[str], year: str, horizon: int,
             lookback: int, max_rows: int, end_index: int | None = None) -> dict:
    ics, spreads = [], []
    upper = min(len(dates) - horizon, end_index) if end_index is not None else len(dates) - horizon
    for index in range(lookback, upper):
        if dates[index][:4] != year:
            continue
        x, y = date_samples(cache, dates, index, horizon, lookback, max_rows)
        if len(y) < 10:
            continue
        score = model.predict(x)
        rank_score = np.argsort(np.argsort(score))
        corr = np.corrcoef(rank_score, y)[0, 1]
        if np.isfinite(corr):
            ics.append(float(corr))
        k = max(1, len(y) // 10)
        order = np.argsort(score)
        spreads.append(float(np.mean(y[order[-k:]]) - np.mean(y[order[:k]])))
    return {"days": len(ics), "rank_ic": float(np.mean(ics)) if ics else None,
            "positive_ic_ratio": float(np.mean(np.asarray(ics) > 0)) if ics else None,
            "top_bottom": float(np.mean(spreads)) if spreads else None}


def run(cache: Path, train_years: set[str], validation_year: str, test_year: str,
        horizon: int = 10, lookback: int = 20, max_rows: int = 2000,
        embargo: int = 10) -> dict:
    dates = sorted(json.loads((cache / "dates.json").read_text(encoding="utf-8")))
    validation_start = next((i for i, date in enumerate(dates) if date[:4] == validation_year), len(dates))
    test_start = next((i for i, date in enumerate(dates) if date[:4] == test_year), len(dates))
    train_end = max(lookback, validation_start - embargo - horizon)
    validation_end = max(lookback, test_start - embargo - horizon)
    train_x, train_y = collect(cache, dates, train_years, horizon, lookback, max_rows, train_end)
    model = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=15,
                                          learning_rate=0.05, l2_regularization=1.0,
                                          random_state=42)
    model.fit(train_x, train_y)
    validation = evaluate(model, cache, dates, validation_year, horizon, lookback, max_rows, validation_end)
    del model
    validation_x, validation_y = collect(cache, dates, {validation_year}, horizon, lookback, max_rows, validation_end)
    model = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=15,
                                          learning_rate=0.05, l2_regularization=1.0,
                                          random_state=42)
    model.fit(np.concatenate((train_x, validation_x)), np.concatenate((train_y, validation_y)))
    test = evaluate(model, cache, dates, test_year, horizon, lookback, max_rows)
    return {"train_rows": int(len(train_y)), "validation_rows": int(len(validation_y)),
            "horizon": horizon, "train_years": sorted(train_years),
            "validation_year": validation_year, "test_year": test_year,
            "embargo_days": embargo,
            "validation": validation, "test": test}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--train-years", nargs="+", default=["2017", "2018", "2019"])
    parser.add_argument("--validation-year", default="2020")
    parser.add_argument("--test-year", default="2021")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--max-rows", type=int, default=2000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.cache, set(args.train_years), args.validation_year, args.test_year,
                 args.horizon, 20, args.max_rows, 10)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
