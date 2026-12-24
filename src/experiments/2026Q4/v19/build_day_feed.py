"""Join model outputs with execution bars by stock code.

The join is deliberately code based. Array position is never treated as a
stable identity because feature and market caches can be built independently.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from execution_simulator import Bar


def _load(cache: Path, field: str, date: str) -> np.ndarray:
    path = cache / field / f"{date}.npy"
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path, mmap_mode="r")


def build_day(feature_right: Path, execution_cache: Path, date: str) -> dict:
    feature_codes = json.loads((feature_right / f"{date}_codes.json").read_text(encoding="utf-8"))
    execution_codes = json.loads(
        (execution_cache / f"{date}_codes.json").read_text(encoding="utf-8")
    )
    scores = np.load(feature_right / f"{date}_log_return.npy", mmap_mode="r")
    if len(feature_codes) != len(scores):
        raise ValueError(f"{date}: feature codes/scores length mismatch")
    positions = {code: i for i, code in enumerate(execution_codes)}
    fields = {field: _load(execution_cache, field, date) for field in
              ("open", "close", "high", "low", "volume", "amount")}
    if any(len(values) != len(execution_codes) for values in fields.values()):
        raise ValueError(f"{date}: execution arrays/codes length mismatch")
    limit_up_path = execution_cache / "limit_up" / f"{date}.npy"
    limit_down_path = execution_cache / "limit_down" / f"{date}.npy"
    suspended_path = execution_cache / "suspended" / f"{date}.npy"
    limit_up = np.load(limit_up_path, mmap_mode="r") if limit_up_path.exists() else None
    limit_down = np.load(limit_down_path, mmap_mode="r") if limit_down_path.exists() else None
    suspended = np.load(suspended_path, mmap_mode="r") if suspended_path.exists() else None
    bars: dict[str, Bar] = {}
    joined_codes: list[str] = []
    joined_scores: list[float] = []
    for feature_index, code in enumerate(feature_codes):
        execution_index = positions.get(code)
        if execution_index is None or not np.isfinite(scores[feature_index]):
            continue
        joined_codes.append(code)
        joined_scores.append(float(scores[feature_index]))
        bars[code] = Bar(
            open=float(fields["open"][execution_index]), close=float(fields["close"][execution_index]),
            high=float(fields["high"][execution_index]), low=float(fields["low"][execution_index]),
            volume=int(fields["volume"][execution_index]), amount=float(fields["amount"][execution_index]),
            limit_up=float(limit_up[execution_index]) if limit_up is not None else None,
            limit_down=float(limit_down[execution_index]) if limit_down is not None else None,
            suspended=bool(suspended[execution_index]) if suspended is not None else False,
        )
    return {"date": date, "codes": joined_codes, "scores": joined_scores, "bars": bars}


def build_days(feature_right: Path, execution_cache: Path, dates: list[str]) -> list[dict]:
    return [build_day(feature_right, execution_cache, date) for date in dates]
