#!/usr/bin/env python3
"""Manual integration check for the legacy sector-neutral prediction output.

This file is intentionally safe to import during pytest collection. Run it
explicitly after generating ``inference_results/all_predictions.csv``.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd


def get_board(code: str) -> str:
    if code.endswith(".SH"):
        return "STAR" if code.startswith("688") else "MAIN_SH"
    if code.endswith(".SZ"):
        return "GEM" if code.startswith("300") else "MAIN_SZ"
    return "OTHER"


def run_integration_check(predictions_path: Path | None = None,
                          test_date: int = 20260921) -> dict[str, bool]:
    predictions_path = predictions_path or (
        Path(__file__).resolve().parents[1] / "inference_results" / "all_predictions.csv"
    )
    if not predictions_path.is_file():
        raise FileNotFoundError(f"prediction output does not exist: {predictions_path}")
    df_all = pd.read_csv(predictions_path)
    required = {"date", "composite_score", "stock_code"}
    missing = required - set(df_all.columns)
    if missing:
        raise ValueError(f"prediction output is missing columns: {sorted(missing)}")
    df = df_all[df_all["date"] == test_date].copy()
    if df.empty:
        raise ValueError(f"no predictions found for date {test_date}")

    from src.inference.sector_neutral_selection import (
        apply_sector_neutral,
        select_top_n_sector_neutral,
    )

    original = df.nlargest(10, "composite_score")
    original_counts = Counter(get_board(str(s)) for s in original["stock_code"])
    neutral_df = apply_sector_neutral(df, max_star_ratio=0.2)
    neutral = select_top_n_sector_neutral(neutral_df, n=10, max_star_ratio=0.2)
    neutral_counts = Counter(get_board(str(s)) for s in neutral["stock_code"])
    return {
        "star_at_most_20_percent": neutral_counts.get("STAR", 0) <= 2,
        "star_reduced": neutral_counts.get("STAR", 0) < original_counts.get("STAR", 0),
        "main_board_increased": (
            neutral_counts.get("MAIN_SH", 0) + neutral_counts.get("MAIN_SZ", 0)
            > original_counts.get("MAIN_SH", 0) + original_counts.get("MAIN_SZ", 0)
        ),
        "total_is_ten": len(neutral) == 10,
    }


if __name__ == "__main__":
    results = run_integration_check()
    for name, passed in results.items():
        print(f"[{ 'PASS' if passed else 'FAIL' }] {name}")
    raise SystemExit(0 if all(results.values()) else 1)
