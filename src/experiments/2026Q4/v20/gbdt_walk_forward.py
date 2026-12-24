"""Small, bounded-memory GBDT walk-forward utilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


@dataclass(frozen=True)
class Fold:
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]


def make_folds(dates: Iterable[str], train_days: int, validation_days: int,
               test_days: int, embargo_days: int = 10) -> list[Fold]:
    ordered = tuple(sorted(set(dates)))
    if min(train_days, validation_days, test_days) <= 0 or embargo_days < 0:
        raise ValueError("window sizes must be positive and embargo non-negative")
    folds = []
    start = 0
    while start + train_days + embargo_days + validation_days + embargo_days + test_days <= len(ordered):
        train_end = start + train_days
        validation_start = train_end + embargo_days
        validation_end = validation_start + validation_days
        test_start = validation_end + embargo_days
        test_end = test_start + test_days
        folds.append(Fold(ordered[start:train_end], ordered[validation_start:validation_end],
                          ordered[test_start:test_end]))
        start = test_start
    return folds


def fit_predict_stream(rows: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]],
                       max_iter: int = 100, max_leaf_nodes: int = 15) -> list[np.ndarray]:
    """Fit one bounded tree per fold; rows yield train_x, train_y, test_x."""
    predictions = []
    for train_x, train_y, test_x in rows:
        model = HistGradientBoostingRegressor(max_iter=max_iter, max_leaf_nodes=max_leaf_nodes,
                                               learning_rate=0.05, l2_regularization=1.0,
                                               random_state=42)
        model.fit(train_x, train_y)
        predictions.append(model.predict(test_x))
        del model
    return predictions
