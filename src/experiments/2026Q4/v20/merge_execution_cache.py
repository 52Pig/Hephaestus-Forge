"""Merge the validated 2017-2025 cache with the later CSV cache.

The merge uses hard links for unchanged arrays, so it does not duplicate the
large historical cache.  The later source uses bare six-digit codes; they are
normalized to the exchange-qualified identifiers used by the primary cache.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np


FIELDS = ("open", "close", "high", "low", "amount", "open_volume",
          "volume", "limit_up", "limit_down")


def normalize_code(value: str) -> str:
    code = str(value).upper()
    if "." in code:
        return code
    digits = code.zfill(6)
    if digits.startswith(("600", "601", "603", "605", "688", "689")):
        suffix = "SH"
    elif digits.startswith(("000", "001", "002", "003", "300", "301")):
        suffix = "SZ"
    elif digits.startswith(("4", "8", "9", "92")):
        suffix = "BJ"
    else:
        suffix = "SZ"
    return f"{digits}.{suffix}"


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _copy_day(source: Path, output: Path, date: str, *, normalize: bool) -> None:
    codes = json.loads((source / f"{date}_codes.json").read_text(encoding="utf-8"))
    if normalize:
        codes = [normalize_code(code) for code in codes]
    if len(codes) != len(set(codes)):
        raise ValueError(f"duplicate normalized codes on {date}")
    (output / f"{date}_codes.json").write_text(
        json.dumps(codes, ensure_ascii=False), encoding="utf-8")
    for field in FIELDS:
        source_path = source / field / f"{date}.npy"
        if not source_path.exists():
            raise FileNotFoundError(str(source_path))
        _link_or_copy(source_path, output / field / f"{date}.npy")
        values = np.load(source_path, mmap_mode="r")
        if len(values) != len(codes):
            raise ValueError(f"{date} {field}: {len(values)} values for {len(codes)} codes")


def merge(base: Path, extension: Path, output: Path, end_date: str) -> dict:
    base_dates = json.loads((base / "dates.json").read_text(encoding="utf-8"))
    extension_dates = json.loads((extension / "dates.json").read_text(encoding="utf-8"))
    selected_extension = [date for date in extension_dates if date > base_dates[-1]
                          and date <= end_date]
    if not selected_extension:
        raise ValueError("extension contains no dates after the base cache")
    missing = [str(extension / field / f"{date}.npy")
               for date in selected_extension for field in FIELDS
               if not (extension / field / f"{date}.npy").exists()]
    if missing:
        raise FileNotFoundError(
            "extension is not an execution-complete cache; missing fields include "
            + ", ".join(missing[:8]))
    dates = list(base_dates) + selected_extension
    if dates != sorted(set(dates)):
        raise ValueError("merged dates are not strictly increasing")
    output.mkdir(parents=True, exist_ok=True)
    for field in FIELDS:
        (output / field).mkdir(parents=True, exist_ok=True)
    for date in base_dates:
        _copy_day(base, output, date, normalize=False)
    for date in selected_extension:
        _copy_day(extension, output, date, normalize=True)
    (output / "dates.json").write_text(json.dumps(dates), encoding="utf-8")
    (output / "README.json").write_text(json.dumps({
        "base_cache": str(base),
        "extension_cache": str(extension),
        "extension_end_date": end_date,
        "dates": [dates[0], dates[-1]],
        "hard_linked": True,
        "code_normalization": "bare code -> exchange-qualified code from prefix",
        "point_in_time": "prices and opening-auction volume must be date-aligned; no later observation is used by this merge",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"dates": len(dates), "start": dates[0], "end": dates[-1],
            "extension_dates": len(selected_extension), "output": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--end-date", default="20260529")
    args = parser.parse_args()
    print(json.dumps(merge(args.base, args.extension, args.output, args.end_date),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
