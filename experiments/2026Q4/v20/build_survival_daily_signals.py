"""Convert point-in-time survival scores into daily Top-1 theme signals.

The survival model writes one row per eligible theme entry and horizon.  This
utility keeps one highest-scored theme per date for a selected odd horizon,
while also writing a score file compatible with the historical member
downloader.  It never uses the outcome label for selection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _odd_horizon(value: int) -> int:
    value = int(value)
    if value < 1 or value % 2 == 0:
        raise ValueError("horizon must be a positive odd trading-session count")
    return value


def build_daily_signals(scores: pd.DataFrame, horizon: int):
    horizon = _odd_horizon(horizon)
    required = {"date", "theme_code", "horizon"}
    missing = required - set(scores.columns)
    if missing:
        raise ValueError(f"score file missing columns: {sorted(missing)}")
    probability_column = None
    for candidate in ("survival_probability", "model_probability", "probability"):
        if candidate in scores.columns:
            probability_column = candidate
            break
    if probability_column is None:
        raise ValueError("score file needs survival_probability or model_probability")

    frame = scores.loc[scores["horizon"].astype(int) == horizon].copy()
    frame["date"] = frame["date"].astype(str).str.replace("-", "", regex=False).str.zfill(8)
    frame["theme_code"] = frame["theme_code"].astype(str).str.split(".").str[0].str.zfill(6)
    frame["model_probability"] = pd.to_numeric(frame[probability_column], errors="coerce")
    frame = frame.dropna(subset=["model_probability"])
    frame = frame.sort_values(
        ["date", "model_probability", "theme_code"],
        ascending=[True, False, True],
        kind="stable",
    )
    if frame.duplicated(["date", "theme_code"]).any():
        raise ValueError("score file has duplicate date/theme rows")
    selected = frame.drop_duplicates("date", keep="first").copy()
    selected["theme"] = selected["theme_code"]
    selected["probability"] = selected["model_probability"]
    daily = selected[["date", "theme", "probability", "horizon"]].copy()
    return frame, daily


def run(scores_path: Path, output: Path, horizon: int) -> dict:
    scores = pd.read_csv(scores_path, dtype={"date": str, "theme_code": str})
    compatible, daily = build_daily_signals(scores, horizon)
    output.mkdir(parents=True, exist_ok=True)
    compatible.to_csv(output / "theme_scores.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(output / "daily_ml_top_theme.csv", index=False, encoding="utf-8-sig")
    summary = {
        "input": str(scores_path.resolve()),
        "horizon": int(horizon),
        "candidate_rows": int(len(compatible)),
        "signal_days": int(daily["date"].nunique()),
        "selection": "highest survival/model probability per date",
        "label_used_for_selection": False,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.scores, args.output, args.horizon), ensure_ascii=False, indent=2))
