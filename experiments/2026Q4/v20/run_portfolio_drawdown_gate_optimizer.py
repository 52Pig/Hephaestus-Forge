"""Calibrate a past-only portfolio drawdown exposure overlay."""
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
    """A fixed 3x3 grid around the current best past-only stock signal."""
    rows = []
    for trigger in (0.03, 0.06, 0.10):
        for sensitivity in (6.0, 10.0, 16.0):
            rows.append(Candidate(
                name=f"portfolio_dd_tr{trigger:.2f}_s{sensitivity:.0f}",
                size_weight=0.35,
                momentum_weight=0.15,
                size_direction="large",
                momentum_lookback=120,
                momentum_skip=20,
                top_k=10,
                keep_rank=20,
                rebalance_every=5,
                exposure_mode="portfolio_drawdown",
                exposure_floor=0.05,
                exposure_sensitivity=sensitivity,
                industry_mode="sector_momentum",
                sector_weight=0.25,
                sector_lookback=120,
                sector_skip=20,
                drawdown_trigger_pct=trigger,
            ))
    return rows


def target_checks(summary: dict[str, Any]) -> dict[str, bool]:
    return {
        "annualized_return_gt_30pct": float(summary["annualized_return"]) > 0.30,
        "max_drawdown_lt_12pct": float(summary["max_drawdown"]) > -0.12,
        "sharpe_gt_1": float(summary["sharpe"]) > 1.0,
    }


def _selection_key(row: dict[str, Any]) -> tuple[int, float, float, float]:
    metrics = row["calibration"]
    checks = target_checks(metrics)
    distance = (
        max(0.0, 0.30 - float(metrics["annualized_return"]))
        + max(0.0, abs(float(metrics["max_drawdown"])) - 0.12)
        + max(0.0, 1.0 - float(metrics["sharpe"]))
    )
    return (
        sum(not value for value in checks.values()),
        distance,
        -float(metrics["sharpe"]),
        -float(metrics["annualized_return"]),
    )


def run_search(execution_dir: Path, cache: Path, market_data: Path,
               output: Path) -> dict[str, Any]:
    market_caps = MarketCapProvider(market_data)
    rows = []
    candidates = candidate_grid()
    for index, candidate in enumerate(candidates, start=1):
        print(f"[{index}/{len(candidates)}] calibration {candidate.name}", flush=True)
        calibration = run_interval(
            execution_dir, cache, candidate,
            CALIBRATION_START, CALIBRATION_END, market_caps,
        )
        rows.append({"candidate": asdict(candidate),
                     "calibration": calibration,
                     "calibration_checks": target_checks(calibration)})

    selected = min(rows, key=_selection_key)
    candidate = Candidate(**selected["candidate"])
    print(f"selected {candidate.name}; running frozen diagnostics", flush=True)
    out_of_sample = run_interval(
        execution_dir, cache, candidate, OOS_START, OOS_END, market_caps,
    )
    full = run_interval(
        execution_dir, cache, candidate,
        CALIBRATION_START, OOS_END, market_caps,
    )
    checks = target_checks(full)
    report = {
        "protocol": {
            "signal_execution": "signal at T close; all portfolio state uses the last completed close; reductions execute at T+1 open",
            "risk_feature": "portfolio drawdown computed from prior marked equity and prior high-watermark only",
            "stock_signal": "point-in-time market cap, 120/20 stock momentum and 120/20 broad-industry momentum, all dated no later than signal T",
            "calibration_period": [CALIBRATION_START, CALIBRATION_END],
            "diagnostic_out_of_sample_period": [OOS_START, OOS_END],
            "full_available_period": [CALIBRATION_START, OOS_END],
            "available_execution_end": "20251231",
            "required_period_end": "20260529",
            "selection": "minimize calibration target violations, then target distance, then prefer higher Sharpe and return",
            "oos_caveat": "2021-2025 results have been inspected in prior experiments and are diagnostic, not a fresh untouched holdout",
            "target": {"annualized_return_gt": 0.30,
                       "max_drawdown_gt": -0.12, "sharpe_gt": 1.0},
        },
        "candidate_count": len(rows),
        "selected": {"candidate": asdict(candidate),
                     "calibration": selected["calibration"],
                     "out_of_sample": out_of_sample,
                     "full_available_period": full},
        "full_target_checks": checks,
        "target_met": all(checks.values()),
        "go_live": False,
        "calibration_candidates": rows,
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
    metrics = ("annualized_return", "max_drawdown", "sharpe")
    print(json.dumps({
        "selected": chosen["candidate"],
        "calibration": {key: chosen["calibration"][key] for key in metrics},
        "out_of_sample": {key: chosen["out_of_sample"][key] for key in metrics},
        "full_available_period": {key: chosen["full_available_period"][key]
                                  for key in metrics},
        "target_checks": report["full_target_checks"],
        "target_met": report["target_met"],
        "go_live": report["go_live"],
        "report": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
