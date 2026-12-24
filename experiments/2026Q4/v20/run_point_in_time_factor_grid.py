"""Search point-in-time momentum/size blends under the existing executor."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from auto_size_factor_optimizer import (
    CALIBRATION_END,
    CALIBRATION_START,
    OOS_END,
    OOS_START,
    Candidate,
    MarketCapProvider,
    run_interval,
)


def candidate_grid() -> list[Candidate]:
    rows: list[Candidate] = []
    # Pure and baseline-blended momentum across multiple formation horizons.
    for lookback, skip in ((20, 0), (20, 5), (60, 0), (60, 5),
                           (120, 0), (120, 20), (252, 20)):
        rows.append(Candidate(
            f"momentum_{lookback}_skip{skip}",
            size_weight=0.0,
            momentum_weight=1.0,
            momentum_lookback=lookback,
            momentum_skip=skip,
        ))
        rows.append(Candidate(
            f"baseline50_momentum50_{lookback}_skip{skip}",
            size_weight=0.0,
            momentum_weight=0.50,
            momentum_lookback=lookback,
            momentum_skip=skip,
        ))
    # Point-in-time size blends; keep the large-cap direction separate from
    # the momentum horizon so the grid remains predeclared and auditable.
    for size_weight, lookback, skip in (
        (0.25, 60, 5), (0.25, 120, 20), (0.25, 252, 20),
        (0.50, 60, 5), (0.50, 120, 20), (0.50, 252, 20),
        (0.75, 60, 5), (0.75, 120, 20), (0.75, 252, 20),
    ):
        rows.append(Candidate(
            f"largecap{size_weight:.2f}_momentum{1-size_weight:.2f}_{lookback}_skip{skip}",
            size_weight=size_weight,
            momentum_weight=1.0 - size_weight,
            size_direction="large",
            momentum_lookback=lookback,
            momentum_skip=skip,
        ))
    # Portfolio concentration is a separate declared axis. These are useful
    # diagnostics for the strongest large-cap/momentum construction.
    for top_k, keep_rank in ((5, 10), (10, 20), (20, 40), (30, 60)):
        rows.append(Candidate(
            f"largecap25_momentum75_120_skip20_top{top_k}",
            size_weight=0.25,
            momentum_weight=0.75,
            size_direction="large",
            momentum_lookback=120,
            momentum_skip=20,
            top_k=top_k,
            keep_rank=keep_rank,
        ))
    return rows


def _summary(row: dict[str, Any]) -> dict[str, Any]:
    summary = row["calibration"]
    return {
        "annualized_return": float(summary["annualized_return"]),
        "sharpe": float(summary["sharpe"]),
        "max_drawdown": float(summary["max_drawdown"]),
    }


def _selection_key(row: dict[str, Any]) -> tuple[int, float, float, float]:
    metrics = _summary(row)
    # Calibration-only selection: first prefer risk-compatible rows, then
    # Sharpe, return and shallower drawdown. No OOS metric enters this key.
    risk_compatible = int(metrics["max_drawdown"] > -0.30)
    return (risk_compatible, metrics["sharpe"], metrics["annualized_return"],
            metrics["max_drawdown"])


def run_search(execution_dir: Path, cache: Path, market_data: Path,
               output: Path) -> dict[str, Any]:
    provider = MarketCapProvider(market_data)
    candidates = candidate_grid()
    rows = []
    for number, candidate in enumerate(candidates, start=1):
        print(f"[{number}/{len(candidates)}] calibration {candidate.name}", flush=True)
        calibration = run_interval(execution_dir, cache, candidate,
                                   CALIBRATION_START, CALIBRATION_END, provider)
        print(f"[{number}/{len(candidates)}] diagnostic OOS {candidate.name}", flush=True)
        oos = run_interval(execution_dir, cache, candidate,
                           OOS_START, OOS_END, provider)
        rows.append({"candidate": asdict(candidate),
                     "calibration": calibration,
                     "out_of_sample": oos})
    selected = max(rows, key=_selection_key)
    candidate = Candidate(**selected["candidate"])
    print(f"selected {candidate.name}; replaying full available interval", flush=True)
    full = run_interval(execution_dir, cache, candidate,
                        CALIBRATION_START, OOS_END, provider)
    checks = {
        "annualized_return_gt_30pct": full["annualized_return"] > 0.30,
        "max_drawdown_lt_12pct": full["max_drawdown"] > -0.12,
        "sharpe_gt_1": full["sharpe"] > 1.0,
    }
    report = {
        "protocol": {
            "signal_execution": "T-close factor values and T+1 open fill with existing A-share costs/constraints",
            "factor_data": "baseline signal score, close-to-close momentum and signal-date market capitalization only",
            "calibration_period": [CALIBRATION_START, CALIBRATION_END],
            "diagnostic_out_of_sample_period": [OOS_START, OOS_END],
            "full_available_period": [CALIBRATION_START, OOS_END],
            "available_execution_end": "20251231",
            "required_period_end": "20260529",
            "selection": "calibration-only Sharpe after excluding calibration drawdown <= -30%",
            "target": {"annualized_return_gt": 0.30,
                       "max_drawdown_gt": -0.12, "sharpe_gt": 1.0},
            "oos_caveat": "2021-2025 has been inspected in earlier experiments and is diagnostic, not an untouched holdout",
        },
        "candidate_count": len(rows),
        "selected": {"candidate": selected["candidate"],
                     "calibration": selected["calibration"],
                     "out_of_sample": selected["out_of_sample"],
                     "full_available_period": full},
        "full_target_checks": checks,
        "target_met": all(checks.values()),
        "go_live": False,
        "candidates": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--market-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_search(args.execution_dir, args.cache, args.market_data, args.output)
    chosen = report["selected"]
    metrics = ("annualized_return", "sharpe", "max_drawdown")
    print(json.dumps({
        "selected": chosen["candidate"],
        "calibration": {key: chosen["calibration"][key] for key in metrics},
        "diagnostic_oos": {key: chosen["out_of_sample"][key] for key in metrics},
        "full_available": {key: chosen["full_available_period"][key] for key in metrics},
        "target_checks": report["full_target_checks"],
        "target_met": report["target_met"],
        "go_live": report["go_live"],
        "report": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
