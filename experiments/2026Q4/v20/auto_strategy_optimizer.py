"""Leakage-safe automatic search for the V20 portfolio controls.

The signal feed is kept fixed while this module searches portfolio controls.
Choices are made from 2018--2020 calibration results and then evaluated on the
untouched 2021--2025 interval.  The 2026 holdout is deliberately not inferred
until its execution feed is present.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from constrained_backtest import run_detailed
from run_rebalance_suite import execution_paths, stream_days


CALIBRATION_START = "20180129"
CALIBRATION_END = "20201231"
OOS_START = "20210104"
OOS_END = "20251231"
FULL_START = CALIBRATION_START
FULL_END = OOS_END


@dataclass(frozen=True)
class Candidate:
    name: str
    top_k: int
    keep_rank: int
    rebalance_every: int
    exposure_mode: str = "none"
    exposure_floor: float = 0.35
    exposure_sensitivity: float = 4.0


def candidate_grid() -> list[Candidate]:
    """Return a small predeclared search grid, independent of test outcomes."""
    candidates: list[Candidate] = []
    for top_k in (5, 10, 15, 20, 30):
        candidates.append(Candidate(
            name=f"top{top_k}_keep{top_k * 2}_r10",
            top_k=top_k, keep_rank=top_k * 2, rebalance_every=10,
        ))
    for rebalance_every in (5, 10, 15, 20):
        candidates.append(Candidate(
            name=f"top20_keep40_r{rebalance_every}",
            top_k=20, keep_rank=40, rebalance_every=rebalance_every,
        ))
    for floor in (0.10, 0.20, 0.30, 0.40):
        candidates.append(Candidate(
            name=f"top20_keep40_r10_daily_floor{floor:.2f}".replace(".", ""),
            top_k=20, keep_rank=40, rebalance_every=10,
            exposure_mode="daily_defensive", exposure_floor=floor,
            exposure_sensitivity=8.0,
        ))
    for floor, sensitivity in ((0.20, 4.0), (0.30, 4.0), (0.20, 6.0),
                               (0.30, 6.0)):
        candidates.append(Candidate(
            name=f"top20_keep40_r10_daily_floor{floor:.2f}_s{sensitivity:.0f}".replace(".", ""),
            top_k=20, keep_rank=40, rebalance_every=10,
            exposure_mode="daily_defensive", exposure_floor=floor,
            exposure_sensitivity=sensitivity,
        ))
    # Preserve declaration order while protecting against accidental duplicates.
    return list({candidate.name: candidate for candidate in candidates}.values())


def _summary(result: dict[str, Any]) -> dict[str, Any]:
    summary = result["summary"]
    return {
        key: summary[key]
        for key in (
            "days", "final_value", "total_return", "annualized_return",
            "sharpe", "max_drawdown", "annualized_volatility", "sortino",
            "calmar", "average_exposure", "avg_turnover", "yearly_returns",
        )
    }


def run_interval(feed_dir: Path, start: str, end: str,
                 candidate: Candidate) -> dict[str, Any]:
    paths = execution_paths(feed_dir, int(start[:4]), int(end[:4]))
    result = run_detailed(
        stream_days(paths, start_date=start, end_date=end),
        initial_cash=1_000_000.0,
        top_k=candidate.top_k,
        max_turnover=0.5,
        keep_rank=candidate.keep_rank,
        minimum_days=0,
        rebalance_every=candidate.rebalance_every,
        participation=0.1,
        commission_rate=0.0003,
        stamp_tax_rate=0.0005,
        transfer_rate=0.00001,
        exposure_mode=candidate.exposure_mode,
        exposure_floor=candidate.exposure_floor,
        exposure_sensitivity=candidate.exposure_sensitivity,
    )
    return _summary(result)


def _eligible(summary: dict[str, Any]) -> bool:
    """Use a conservative calibration risk filter before selecting a model."""
    return float(summary["max_drawdown"]) >= -0.35 and float(summary["sharpe"]) > 0.0


def _selection_key(row: dict[str, Any]) -> tuple[float, float, float, float]:
    """Prefer calibration Sharpe, then return, then shallower drawdown."""
    calibration = row["calibration"]
    return (
        float(calibration["sharpe"]),
        float(calibration["annualized_return"]),
        float(calibration["max_drawdown"]),
        -float(row["candidate"]["top_k"]),
    )


def run_search(feed_dir: Path, output: Path) -> dict[str, Any]:
    candidates = candidate_grid()
    rows: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates, start=1):
        print(f"[{index}/{len(candidates)}] calibration {candidate.name}", flush=True)
        calibration = run_interval(feed_dir, CALIBRATION_START, CALIBRATION_END, candidate)
        print(f"[{index}/{len(candidates)}] out_of_sample {candidate.name}", flush=True)
        out_of_sample = run_interval(feed_dir, OOS_START, OOS_END, candidate)
        rows.append({
            "candidate": asdict(candidate),
            "calibration": calibration,
            "out_of_sample": out_of_sample,
            "calibration_eligible": _eligible(calibration),
        })

    eligible = [row for row in rows if row["calibration_eligible"]]
    selected = max(eligible or rows, key=_selection_key)
    selected_candidate = Candidate(**selected["candidate"])
    print(f"selected {selected_candidate.name}; replaying full available interval", flush=True)
    full = run_interval(feed_dir, FULL_START, FULL_END, selected_candidate)

    oos_best_return = max(rows, key=lambda row: row["out_of_sample"]["annualized_return"])
    oos_best_risk_adjusted = min(
        (row for row in rows if row["out_of_sample"]["max_drawdown"] >= -0.1131),
        key=lambda row: row["out_of_sample"]["annualized_return"],
        default=None,
    )
    result = {
        "protocol": {
            "signal_feed": str(feed_dir),
            "calibration_period": [CALIBRATION_START, CALIBRATION_END],
            "out_of_sample_period": [OOS_START, OOS_END],
            "full_available_period": [FULL_START, FULL_END],
            "selection": "highest calibration Sharpe among positive-Sharpe candidates with calibration drawdown >= -35%",
            "execution": "T-close signal, T+1-open fills, costs and constraints enabled",
            "user_target": {
                "required_period": ["20180129", "20260529"],
                "minimum_final_value_multiple": 10.3,
                "minimum_annualized_return": 0.3229,
                "maximum_drawdown": -0.1131,
            },
            "available_data_end": "20251231",
        },
        "candidate_count": len(rows),
        "selected": {
            "candidate": selected["candidate"],
            "calibration": selected["calibration"],
            "out_of_sample": selected["out_of_sample"],
            "full_available_period": full,
        },
        "best_oos_annualized_return": oos_best_return,
        "best_oos_return_under_11_31pct_drawdown": oos_best_risk_adjusted,
        "candidates": rows,
        "target_met": False,
        "go_live": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_search(args.execution_dir, args.output)
    selected = result["selected"]
    print(json.dumps({
        "selected": selected["candidate"],
        "calibration": {
            key: selected["calibration"][key]
            for key in ("annualized_return", "sharpe", "max_drawdown")
        },
        "out_of_sample": {
            key: selected["out_of_sample"][key]
            for key in ("annualized_return", "sharpe", "max_drawdown")
        },
        "full_available_period": {
            key: selected["full_available_period"][key]
            for key in ("final_value", "annualized_return", "max_drawdown")
        },
        "report": str(args.output),
        "target_met": False,
        "go_live": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
