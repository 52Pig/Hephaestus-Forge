"""Calibrate portfolio breadth/rebalance cadence, then freeze one candidate."""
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
    signals = [
        ("baseline_lowvol_liquid", 0.0, 0.0, "small", "none", 0.0, 120, 20),
        ("largecap35_mom15", 0.35, 0.15, "large", "none", 0.0, 120, 20),
        ("largecap35_mom15_sector25", 0.35, 0.15, "large",
         "sector_momentum", 0.25, 120, 20),
    ]
    rows = []
    for name, size_weight, momentum_weight, direction, industry_mode, sector_weight, lookback, skip in signals:
        for top_k in (5, 10, 20):
            for rebalance_every in (5, 10, 20):
                rows.append(Candidate(
                    f"{name}_top{top_k}_r{rebalance_every}",
                    size_weight=size_weight,
                    momentum_weight=momentum_weight,
                    size_direction=direction,
                    momentum_lookback=lookback,
                    momentum_skip=skip,
                    top_k=top_k,
                    keep_rank=top_k * 2,
                    rebalance_every=rebalance_every,
                    industry_mode=industry_mode,
                    sector_weight=sector_weight,
                    sector_lookback=120,
                    sector_skip=20,
                ))
    return rows


def target_distance(summary: dict[str, Any]) -> float:
    return (
        max(0.0, 0.30 - float(summary["annualized_return"]))
        + max(0.0, abs(float(summary["max_drawdown"])) - 0.12)
        + max(0.0, 1.0 - float(summary["sharpe"]))
    )


def _selection_key(row: dict[str, Any]) -> tuple[int, float, float, float]:
    metrics = row["calibration"]
    checks = (
        float(metrics["annualized_return"]) > 0.30,
        float(metrics["max_drawdown"]) > -0.12,
        float(metrics["sharpe"]) > 1.0,
    )
    return (
        sum(not passed for passed in checks),
        target_distance(metrics),
        -float(metrics["sharpe"]),
        -float(metrics["annualized_return"]),
    )


def _checks(summary: dict[str, Any]) -> dict[str, bool]:
    return {
        "annualized_return_gt_30pct": summary["annualized_return"] > 0.30,
        "max_drawdown_lt_12pct": summary["max_drawdown"] > -0.12,
        "sharpe_gt_1": summary["sharpe"] > 1.0,
    }


def run_search(execution_dir: Path, cache: Path, market_data: Path,
               output: Path) -> dict[str, Any]:
    provider = MarketCapProvider(market_data)
    rows = []
    candidates = candidate_grid()
    for index, candidate in enumerate(candidates, start=1):
        print(f"[{index}/{len(candidates)}] calibration {candidate.name}", flush=True)
        calibration = run_interval(execution_dir, cache, candidate,
                                   CALIBRATION_START, CALIBRATION_END, provider)
        rows.append({"candidate": asdict(candidate), "calibration": calibration})

    selected = min(rows, key=_selection_key)
    candidate = Candidate(**selected["candidate"])
    print(f"selected {candidate.name}; running frozen diagnostics", flush=True)
    oos = run_interval(execution_dir, cache, candidate,
                       OOS_START, OOS_END, provider)
    full = run_interval(execution_dir, cache, candidate,
                        CALIBRATION_START, OOS_END, provider)
    report = {
        "protocol": {
            "signal_execution": "T-close point-in-time features and T+1 open execution with existing A-share costs/constraints",
            "calibration_period": [CALIBRATION_START, CALIBRATION_END],
            "diagnostic_out_of_sample_period": [OOS_START, OOS_END],
            "full_available_period": [CALIBRATION_START, OOS_END],
            "available_execution_end": "20251231",
            "required_period_end": "20260529",
            "selection": "minimize number of calibration target violations, then target distance; ties prefer Sharpe and return",
            "oos_caveat": "2021-2025 has been viewed in previous experiments and is diagnostic rather than untouched holdout",
            "target": {"annualized_return_gt": 0.30,
                       "max_drawdown_gt": -0.12, "sharpe_gt": 1.0},
        },
        "candidate_count": len(rows),
        "selected": {"candidate": selected["candidate"],
                     "calibration": selected["calibration"],
                     "out_of_sample": oos,
                     "full_available_period": full},
        "calibration_top10": [
            {"candidate": row["candidate"], "calibration": row["calibration"]}
            for row in sorted(rows, key=_selection_key)[:10]
        ],
        "full_target_checks": _checks(full),
        "target_met": all(_checks(full).values()),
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
        "diagnostic_oos": {key: chosen["out_of_sample"][key] for key in metrics},
        "full_available": {key: chosen["full_available_period"][key] for key in metrics},
        "target_checks": report["full_target_checks"],
        "target_met": report["target_met"],
        "go_live": report["go_live"],
        "report": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
