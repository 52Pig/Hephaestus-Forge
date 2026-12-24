"""Leakage-safe, CPU-only cross-sectional ranking baselines."""
from __future__ import annotations

from typing import Iterable, Mapping
import numpy as np


def percentile_rank(values: Iterable[float], valid_mask: Iterable[bool]) -> np.ndarray:
    """Return [0, 1] ranks using only rows in this signal date."""
    values_array = np.asarray(list(values), dtype=np.float64)
    valid_array = np.asarray(list(valid_mask), dtype=bool)
    if values_array.shape != valid_array.shape:
        raise ValueError("values and valid_mask must have the same shape")
    output = np.full(values_array.shape, np.nan)
    indices = np.flatnonzero(valid_array & np.isfinite(values_array))
    if indices.size:
        order = indices[np.argsort(values_array[indices], kind="mergesort")]
        output[order] = np.linspace(0.0, 1.0, indices.size)
    return output


def industry_neutral_score(
    features: Mapping[str, Iterable[float]],
    industries: Iterable[str],
    valid_mask: Iterable[bool],
    weights: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Rank features after subtracting same-date industry means.

    Industry means are computed from the current signal date only. Missing or
    invalid rows remain NaN and cannot enter a portfolio.
    """
    if not features:
        raise ValueError("features must not be empty")
    mask = np.asarray(list(valid_mask), dtype=bool)
    groups = np.asarray(list(industries), dtype=object)
    if groups.shape != mask.shape:
        raise ValueError("industries and valid_mask must have the same shape")
    weights = weights or {name: 1.0 for name in features}
    score = np.zeros(mask.shape, dtype=np.float64)
    used = False
    for name, values in features.items():
        values_array = np.asarray(list(values), dtype=np.float64)
        if values_array.shape != mask.shape:
            raise ValueError(f"feature {name} has incompatible shape")
        centered = values_array.copy()
        for group in np.unique(groups[mask]):
            group_mask = mask & (groups == group) & np.isfinite(values_array)
            if np.any(group_mask):
                centered[group_mask] -= np.mean(values_array[group_mask])
        ranks = percentile_rank(centered, mask & np.isfinite(centered))
        score += float(weights.get(name, 0.0)) * np.nan_to_num(ranks, nan=0.0)
        used = used or bool(weights.get(name, 0.0))
    if not used:
        raise ValueError("at least one feature weight must be non-zero")
    score[~mask] = np.nan
    return score


def composite_score(
    momentum: Iterable[float],
    volatility: Iterable[float],
    liquidity: Iterable[float],
    valid_mask: Iterable[bool],
    momentum_weight: float = 0.45,
    volatility_weight: float = 0.30,
    liquidity_weight: float = 0.25,
) -> np.ndarray:
    """Combine ranks; lower volatility is preferred, higher liquidity preferred."""
    mask = np.asarray(list(valid_mask), dtype=bool)
    momentum_rank = percentile_rank(momentum, mask)
    volatility_rank = percentile_rank(volatility, mask)
    liquidity_rank = percentile_rank(liquidity, mask)
    score = (momentum_weight * np.nan_to_num(momentum_rank, nan=0.0)
             + volatility_weight * (1.0 - np.nan_to_num(volatility_rank, nan=1.0))
             + liquidity_weight * np.nan_to_num(liquidity_rank, nan=0.0))
    score[~mask] = np.nan
    return score
