"""Portfolio turnover controls independent from signal generation."""
from __future__ import annotations

from typing import Iterable, Mapping


def select_with_buffer(
    ranked_codes: Iterable[str],
    held_codes: Iterable[str],
    top_k: int,
    keep_rank: int | None = None,
) -> list[str]:
    """Keep existing holdings through a wider rank band before replacing them."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    ranked = list(ranked_codes)
    held = set(held_codes)
    band = keep_rank if keep_rank is not None else top_k * 2
    if band < top_k:
        raise ValueError("keep_rank must be at least top_k")
    selected = [code for code in ranked[:band] if code in held]
    selected.extend(code for code in ranked if code not in selected)
    return selected[:top_k]


def cap_target_turnover(
    current_value: Mapping[str, float],
    target_value: Mapping[str, float],
    portfolio_value: float,
    max_turnover: float,
) -> dict[str, float]:
    """Scale trades toward targets so gross traded value stays bounded."""
    if portfolio_value <= 0 or max_turnover < 0:
        raise ValueError("portfolio_value must be positive and max_turnover non-negative")
    # Stable ordering is required because buy order affects cash allocation
    # under lot sizes and partial fills.
    codes = sorted(set(current_value) | set(target_value))
    trades = {code: target_value.get(code, 0.0) - current_value.get(code, 0.0) for code in codes}
    gross = sum(abs(value) for value in trades.values())
    limit = portfolio_value * max_turnover
    scale = min(1.0, limit / gross) if gross > 0 else 1.0
    return {code: current_value.get(code, 0.0) + value * scale for code, value in trades.items()}


def apply_min_holding_period(selected_codes, held_since, current_day, minimum_days):
    """Keep positions that have not reached the minimum holding period."""
    if minimum_days < 0:
        raise ValueError("minimum_days must be non-negative")
    protected = [code for code, start in held_since.items()
                 if current_day - start < minimum_days]
    return list(dict.fromkeys(list(selected_codes) + protected))


def filter_score_changes(scores, previous_scores, threshold):
    """Keep only scores that changed materially since the last signal."""
    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    return {code: score for code, score in scores.items()
            if code not in previous_scores or abs(score - previous_scores[code]) >= threshold}
