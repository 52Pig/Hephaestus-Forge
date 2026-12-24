"""Search past-only industry-momentum overlays."""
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
    rows = []
    for sector_weight, lookback, skip in (
        (0.25, 20, 5), (0.25, 60, 5), (0.25, 120, 20),
        (0.50, 20, 5), (0.50, 60, 5), (0.50, 120, 20),
        (0.75, 60, 5), (0.75, 120, 20),
    ):
        base_weight = 1.0 - sector_weight
        rows.append(Candidate(
            f"lowvol{base_weight:.2f}_sector{sector_weight:.2f}_{lookback}_skip{skip}",
            sector_weight=sector_weight,
            sector_lookback=lookback,
            sector_skip=skip,
            industry_mode="sector_momentum",
        ))
        if sector_weight <= 0.50:
            rows.append(Candidate(
                f"largecap35_mom15_sector{sector_weight:.2f}_{lookback}_skip{skip}",
                size_weight=0.35,
                momentum_weight=0.15,
                sector_weight=sector_weight,
                size_direction="large",
                momentum_lookback=120,
                momentum_skip=20,
                sector_lookback=lookback,
                sector_skip=skip,
                industry_mode="sector_momentum",
            ))
    return rows


def _selection_key(row: dict[str, Any]) -> tuple[int, float, float, float]:
    metrics = row["calibration"]
    return (
        int(float(metrics["max_drawdown"]) > -0.30),
        float(metrics["sharpe"]),
        float(metrics["annualized_return"]),
        float(metrics["max_drawdown"]),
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
        print(f"[{index}/{len(candidates)}] diagnostic OOS {candidate.name}", flush=True)
        oos = run_interval(execution_dir, cache, candidate,
                           OOS_START, OOS_END, provider)
        rows.append({"candidate": asdict(candidate),
                     "calibration": calibration,
                     "out_of_sample": oos})
    selected = max(rows, key=_selection_key)
    candidate = Candidate(**selected["candidate"])
    print(f"selected {candidate.name}; replaying full interval", flush=True)
    full = run_interval(execution_dir, cache, candidate,
                        CALIBRATION_START, OOS_END, provider)
    report = {
        "protocol": {
            "signal_execution": "T-close data and T+1 open fills under existing execution constraints/costs",
            "sector_feature": "median same-date stock return by broad SW1 industry; all prices end no later than T",
            "industry_source": "raw point-in-time market snapshot dated signal_date T; no static or future backfill",
            "calibration_period": [CALIBRATION_START, CALIBRATION_END],
            "diagnostic_out_of_sample_period": [OOS_START, OOS_END],
            "full_available_period": [CALIBRATION_START, OOS_END],
            "available_execution_end": "20251231",
            "required_period_end": "20260529",
            "selection": "calibration-only Sharpe after preferring drawdown above -30%",
            "target": {"annualized_return_gt": 0.30,
                       "max_drawdown_gt": -0.12, "sharpe_gt": 1.0},
        },
        "candidate_count": len(rows),
        "selected": {"candidate": selected["candidate"],
                     "calibration": selected["calibration"],
                     "out_of_sample": selected["out_of_sample"],
                     "full_available_period": full},
        "full_target_checks": _checks(full),
        "target_met": all(_checks(full).values()),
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
    selected = report["selected"]
    metrics = ("annualized_return", "max_drawdown", "sharpe")
    print(json.dumps({
        "selected": selected["candidate"],
        "calibration": {key: selected["calibration"][key] for key in metrics},
        "diagnostic_oos": {key: selected["out_of_sample"][key] for key in metrics},
        "full_available": {key: selected["full_available_period"][key] for key in metrics},
        "target_checks": report["full_target_checks"],
        "target_met": report["target_met"],
        "go_live": report["go_live"],
        "report": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
