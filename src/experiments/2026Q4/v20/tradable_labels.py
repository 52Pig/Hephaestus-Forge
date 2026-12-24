"""Point-in-time, execution-aware labels for A-share ranking experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Sequence
import numpy as np


@dataclass(frozen=True)
class LabelConfig:
    horizons: tuple[int, ...] = (5, 10, 20)
    cost_bps: float = 12.0
    buy_limit_tolerance: float = 1e-8
    sell_limit_tolerance: float = 1e-8


def _as_float(values: Sequence[float], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return array


def build_tradable_labels(
    dates: Sequence[str],
    close: Sequence[float],
    open_price: Sequence[float],
    limit_up: Sequence[bool],
    limit_down: Sequence[bool],
    suspended: Sequence[bool],
    exit_open_price: Sequence[float] | None = None,
    config: LabelConfig = LabelConfig(),
) -> Dict[str, np.ndarray]:
    """Build labels using only observations after each signal date.

    Prices and status arrays are aligned by trading date for one stock. The
    returned ``tradability_mask`` requires a valid T+1 opening purchase and a
    valid exit on the horizon date. No future value is returned as a feature.
    """
    if len(dates) != len(close) or list(dates) != sorted(dates):
        raise ValueError("dates must align with prices and be sorted")
    close_array = _as_float(close, "close")
    open_array = _as_float(open_price, "open_price")
    exit_open_array = _as_float(
        open_price if exit_open_price is None else exit_open_price,
        "exit_open_price",
    )
    arrays = [np.asarray(value) for value in (limit_up, limit_down, suspended)]
    length = len(close_array)
    if any(len(value) != length for value in [open_array, exit_open_array, *arrays]):
        raise ValueError("all arrays must have the same length")
    if any(horizon <= 0 for horizon in config.horizons):
        raise ValueError("horizons must be positive")

    valid_price = np.isfinite(close_array) & (close_array > 0) & np.isfinite(open_array) & (open_array > 0)
    result: Dict[str, np.ndarray] = {}
    masks = []
    for horizon in config.horizons:
        future_index = np.arange(length) + horizon
        exit_exists = future_index < length
        next_exists = np.arange(length) + 1 < length
        next_index = np.minimum(np.arange(length) + 1, length - 1)
        exit_index = np.minimum(future_index, length - 1)
        buyable = next_exists & ~np.asarray(suspended)[next_index] & ~np.asarray(limit_up)[next_index]
        sellable = exit_exists & ~np.asarray(suspended)[exit_index] & ~np.asarray(limit_down)[exit_index]
        valid_exit = (exit_exists & np.isfinite(exit_open_array[exit_index])
                      & (exit_open_array[exit_index] > 0))
        mask = valid_price & valid_exit & buyable & sellable
        raw_return = np.full(length, np.nan)
        raw_return[mask] = (exit_open_array[exit_index[mask]]
                            / open_array[next_index[mask]] - 1.0)
        cost = config.cost_bps / 10000.0
        net_return = raw_return - 2.0 * cost
        result[f"future_return_h{horizon}"] = raw_return
        result[f"excess_return_h{horizon}"] = net_return
        result[f"label_valid_h{horizon}"] = mask
        result[f"rank_h{horizon}"] = cross_sectional_rank(net_return, mask)
        masks.append(mask)
    combined = np.logical_and.reduce(masks) if masks else np.zeros(length, dtype=bool)
    result["label_valid"] = combined
    result["tradability_mask"] = combined
    result["reason"] = np.where(combined, "valid", "untradable_or_missing")
    return result


def cross_sectional_rank(values: Iterable[float], valid_mask: Iterable[bool]) -> np.ndarray:
    """Return percentile ranks among valid same-date observations."""
    array = np.asarray(list(values), dtype=np.float64)
    mask = np.asarray(list(valid_mask), dtype=bool)
    if array.shape != mask.shape:
        raise ValueError("values and valid_mask must have the same shape")
    ranks = np.full(array.shape, np.nan)
    indices = np.flatnonzero(mask & np.isfinite(array))
    if len(indices):
        order = indices[np.argsort(array[indices], kind="mergesort")]
        ranks[order] = np.linspace(0.0, 1.0, len(order))
    return ranks
