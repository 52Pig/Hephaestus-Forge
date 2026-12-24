"""Test stronger point-in-time market-risk exposure gates."""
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
    """A fixed grid of stronger exposure floors and stress sensitivities."""
    return [
        Candidate(
            f"largecap35_momentum15_gate_f{floor:.2f}_s{sensitivity:.0f}",
            size_weight=0.35,
            momentum_weight=0.15,
            size_direction="large",
            exposure_mode="daily_defensive",
            exposure_floor=floor,
            exposure_sensitivity=sensitivity,
        )
        for floor in (0.01, 0.05, 0.10)
        for sensitivity in (8.0, 12.0, 20.0)
    ]


def target_checks(summary: dict[str, Any]) -> dict[str, bool]:
    return {
        "annualized_return_gt_30pct": summary["annualized_return"] > 0.30,
        "max_drawdown_lt_12pct": summary["max_drawdown"] > -0.12,
        "sharpe_gt_1": summary["sharpe"] > 1.0,
    }


def run_search(execution_dir: Path, cache: Path, market_data: Path,
               output: Path) -> dict[str, Any]:
    market_caps = MarketCapProvider(market_data)
    rows = []
    for index, candidate in enumerate(candidate_grid(), start=1):
        print(f"[{index}/9] calibration {candidate.name}", flush=True)
        calibration = run_interval(execution_dir, cache, candidate,
                                   CALIBRATION_START, CALIBRATION_END, market_caps)
        print(f"[{index}/9] diagnostic OOS {candidate.name}", flush=True)
        oos = run_interval(execution_dir, cache, candidate,
                           OOS_START, OOS_END, market_caps)
        rows.append({"candidate": asdict(candidate),
                     "calibration": calibration,
                     "calibration_checks": target_checks(calibration),
                     "diagnostic_out_of_sample": oos,
                     "oos_checks": target_checks(oos)})

    # Select only from the calibration interval. Prefer candidates satisfying
    # the risk/quality gates; otherwise penalize each unmet target explicitly.
    def calibration_loss(row: dict[str, Any]) -> tuple[float, float, float]:
        metrics = row["calibration"]
        checks = row["calibration_checks"]
        unmet = sum(not passed for passed in checks.values())
        distance = (
            max(0.0, 0.30 - metrics["annualized_return"])
            + max(0.0, abs(metrics["max_drawdown"]) - 0.12)
            + max(0.0, 1.0 - metrics["sharpe"])
        )
        return (float(unmet), distance, -float(metrics["sharpe"]))

    selected = min(rows, key=calibration_loss)
    candidate = Candidate(**selected["candidate"])
    print(f"selected {candidate.name}; replaying full interval", flush=True)
    full = run_interval(execution_dir, cache, candidate,
                        CALIBRATION_START, OOS_END, market_caps)
    report = {
        "protocol": {
            "signal_execution": "T-close factors and regime; T+1 open execution with existing A-share costs and constraints",
            "risk_feature": "20-session market median return and breadth ending at signal date T",
            "risk_rule": "reduce exposure when the past-only stress score increases; restore only on scheduled rebalance",
            "calibration_period": [CALIBRATION_START, CALIBRATION_END],
            "diagnostic_out_of_sample_period": [OOS_START, OOS_END],
            "full_available_period": [CALIBRATION_START, OOS_END],
            "available_execution_end": "20251231",
            "required_period_end": "20260529",
            "selection": "calibration-only target violations, then target distance, then Sharpe",
            "oos_caveat": "2021-2025 has been inspected in prior experiments and is diagnostic, not an untouched holdout",
            "target": {"annualized_return_gt": 0.30,
                       "max_drawdown_gt": -0.12, "sharpe_gt": 1.0},
        },
        "candidate_count": len(rows),
        "selected": {
            "candidate": selected["candidate"],
            "calibration": selected["calibration"],
            "diagnostic_out_of_sample": selected["diagnostic_out_of_sample"],
            "full_available_period": full,
        },
        "full_target_checks": target_checks(full),
        "target_met": all(target_checks(full).values()),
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
    metrics = ("annualized_return", "max_drawdown", "sharpe")
    print(json.dumps({
        "selected": chosen["candidate"],
        "calibration": {key: chosen["calibration"][key] for key in metrics},
        "diagnostic_oos": {
            key: chosen["diagnostic_out_of_sample"][key] for key in metrics
        },
        "full_available_period": {
            key: chosen["full_available_period"][key] for key in metrics
        },
        "target_checks": report["full_target_checks"],
        "target_met": report["target_met"],
        "go_live": report["go_live"],
        "report": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
