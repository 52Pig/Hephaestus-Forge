"""Prevent future target columns from entering model features."""
from __future__ import annotations

FUTURE_TOKENS = ("next", "forward", "future", "horizon", "label", "target")


def is_future_field(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in FUTURE_TOKENS)


def split_features_targets(record: dict) -> tuple[dict, dict]:
    raw_features = record.get("features", {})
    raw_targets = record.get("targets", {})
    leaked = [name for name in raw_features if is_future_field(name)]
    if leaked:
        raise ValueError(f"future fields found in features: {leaked}")
    return dict(raw_features), dict(raw_targets)
