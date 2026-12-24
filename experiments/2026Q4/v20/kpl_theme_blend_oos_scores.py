"""Blend two point-in-time theme score feeds by daily cross-sectional rank."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def blend_score_frames(left: pd.DataFrame, right: pd.DataFrame, left_weight: float = 0.5):
    if not 0.0 <= left_weight <= 1.0:
        raise ValueError("left_weight must be between 0 and 1")
    required = {"date", "theme", "score"}
    for name, frame in (("left", left), ("right", right)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} score feed missing columns: {sorted(missing)}")
        if frame.duplicated(["date", "theme"]).any():
            raise ValueError(f"{name} score feed has duplicate date/theme rows")

    left = left[["date", "theme", "score"]].rename(columns={"score": "left_score"})
    right = right[["date", "theme", "score"]].rename(columns={"score": "right_score"})
    paired = left.merge(right, on=["date", "theme"], how="inner", validate="one_to_one")
    paired = paired.dropna(subset=["left_score", "right_score"]).copy()
    if paired.empty:
        raise ValueError("score feeds have no finite date/theme rows in common")
    paired["left_rank"] = paired.groupby("date")["left_score"].rank(method="average", pct=True)
    paired["right_rank"] = paired.groupby("date")["right_score"].rank(method="average", pct=True)
    paired["score"] = (left_weight * paired["left_rank"] +
                       (1.0 - left_weight) * paired["right_rank"])
    paired = paired.sort_values(["date", "score", "theme"], ascending=[True, False, True])
    daily = paired.drop_duplicates("date")[ ["date", "theme", "score"] ].rename(
        columns={"score": "probability"})
    paired = paired[["date", "theme", "score", "left_rank", "right_rank"]]
    return paired, daily


def main(args):
    left = pd.read_csv(args.left / "theme_oos_scores.csv", dtype={"date": str, "theme": str})
    right = pd.read_csv(args.right / "theme_oos_scores.csv", dtype={"date": str, "theme": str})
    paired, daily = blend_score_frames(left, right, args.left_weight)
    args.output.mkdir(parents=True, exist_ok=True)
    paired.to_csv(args.output / "theme_oos_scores.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(args.output / "daily_ml_top_theme.csv", index=False, encoding="utf-8-sig")
    result = {
        "method": "weighted average of same-day cross-sectional percentile ranks",
        "left_weight": args.left_weight,
        "right_weight": 1.0 - args.left_weight,
        "inputs": [str(args.left), str(args.right)],
        "common_theme_day_rows": int(len(paired)),
        "signal_days": int(daily.date.nunique()),
        "mean_themes_per_day": float(paired.groupby("date").size().mean()),
        "future_data_used_for_blending": False,
    }
    (args.output / "blend_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--left-weight", type=float, default=0.5)
    main(parser.parse_args())
