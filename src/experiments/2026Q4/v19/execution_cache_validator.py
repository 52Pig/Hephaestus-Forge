"""Validation for normalized V19 execution caches.

Validation is intentionally strict: a malformed day must be rejected before
backtesting instead of being interpreted as a tradable zero or misaligned row.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


REQUIRED_FIELDS = ("open", "close", "high", "low", "volume", "amount")


def validate_day(cache: Path, date: str) -> list[str]:
    errors: list[str] = []
    codes_path = cache / f"{date}_codes.json"
    if not codes_path.exists():
        return [f"{date}: missing codes file"]
    try:
        codes = json.loads(codes_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{date}: invalid codes file: {exc}"]
    if not isinstance(codes, list) or not all(isinstance(c, str) for c in codes):
        errors.append(f"{date}: codes must be a list of strings")
    expected = len(codes) if isinstance(codes, list) else 0
    for field in REQUIRED_FIELDS:
        path = cache / field / f"{date}.npy"
        if not path.exists():
            errors.append(f"{date}: missing {field}")
            continue
        try:
            values = np.load(path, mmap_mode="r")
        except (OSError, ValueError) as exc:
            errors.append(f"{date}: cannot read {field}: {exc}")
            continue
        if values.ndim != 1 or len(values) != expected:
            errors.append(f"{date}: {field} length {len(values)} != codes {expected}")
        if not np.isfinite(values).all():
            errors.append(f"{date}: {field} contains non-finite values")
        if field in {"open", "close", "high", "low", "volume", "amount"} and (values < 0).any():
            errors.append(f"{date}: {field} contains negative values")
    return errors


def validate_cache(cache: Path) -> dict[str, list[str]]:
    dates_path = cache / "dates.json"
    dates = json.loads(dates_path.read_text(encoding="utf-8"))
    return {date: validate_day(cache, date) for date in dates}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    report = validate_cache(args.cache)
    failures = {date: errors for date, errors in report.items() if errors}
    print(json.dumps({"dates_checked": len(report), "invalid_dates": len(failures),
                      "sample_errors": dict(list(failures.items())[:20])},
                     ensure_ascii=False, indent=2))
    raise SystemExit(1 if failures else 0)
