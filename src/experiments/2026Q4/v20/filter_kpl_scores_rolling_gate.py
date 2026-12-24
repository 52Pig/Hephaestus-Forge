from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def select_daily_top1(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    required = {"date", "theme_code", "model_probability", "horizon"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"score file missing columns: {sorted(missing)}")
    selected = frame.loc[frame["horizon"] == horizon].copy()
    selected["date"] = (selected["date"].astype(str).str.replace("-", "", regex=False)
                         .str.zfill(8))
    selected["theme_code"] = selected["theme_code"].astype(str).str.replace(
        r"\.0$", "", regex=True)
    selected["model_probability"] = pd.to_numeric(
        selected["model_probability"], errors="coerce")
    selected = selected.dropna(subset=["model_probability"])
    selected = selected.sort_values(
        ["date", "model_probability", "theme_code"],
        ascending=[True, False, True],
    )
    return selected.groupby("date", as_index=False, sort=True).first()


def prior_rolling_quantile(values: pd.Series, window: int, quantile: float,
                           min_history: int | None = None) -> pd.Series:
    if window < 1:
        raise ValueError("window must be positive")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between 0 and 1")
    if min_history is None:
        min_history = window
    if min_history < 1 or min_history > window:
        raise ValueError("min_history must be between 1 and window")
    return values.shift(1).rolling(window, min_periods=min_history).quantile(quantile)


def apply_gate(frame: pd.DataFrame, window: int, quantile: float,
               min_history: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    top1 = frame.sort_values("date").reset_index(drop=True).copy()
    threshold = prior_rolling_quantile(
        top1["model_probability"], window, quantile, min_history)
    top1["rolling_gate_threshold"] = threshold
    top1["rolling_gate_selected"] = (
        np.isfinite(top1["model_probability"].to_numpy(dtype=float)) &
        np.isfinite(threshold.to_numpy(dtype=float)) &
        (top1["model_probability"] >= threshold)
    )
    selected = top1.loc[top1["rolling_gate_selected"]].copy()
    return selected, top1


def run(args: argparse.Namespace) -> None:
    frame = pd.read_csv(args.input, dtype={"date": str, "theme_code": str})
    top1 = select_daily_top1(frame, args.horizon)
    selected, diagnostics = apply_gate(
        top1, args.window, args.quantile, args.min_history)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    selected.drop(columns=["rolling_gate_threshold", "rolling_gate_selected"]).to_csv(
        args.output, index=False, encoding="utf-8-sig")
    diagnostics.to_csv(args.diagnostics, index=False, encoding="utf-8-sig")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--window", type=int, default=63)
    parser.add_argument("--quantile", type=float, required=True)
    parser.add_argument("--min-history", type=int, default=None)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
