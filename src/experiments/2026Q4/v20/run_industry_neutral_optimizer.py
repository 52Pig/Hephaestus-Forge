"""Search past-only industry-neutral stock rankings and portfolio breadth."""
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
    specs = [
        ("lowvol_baseline", 0.0, 0.0, "small", 120, 20),
        ("largecap25", 0.25, 0.0, "large", 120, 20),
        ("largecap35_mom15", 0.35, 0.15, "large", 120, 20),
        ("largecap50_mom50", 0.50, 0.50, "large", 120, 20),
        ("largecap75_mom25_60", 0.75, 0.25, "large", 60, 5),
        ("smallcap20_mom20", 0.20, 0.20, "small", 120, 20),
    ]
    rows = []
    for name, size_weight, momentum_weight, direction, lookback, skip in specs:
        for industry_mode in (("none",) if name == "lowvol_baseline" else ("none", "neutral")):
            breadths = (10, 20) if industry_mode == "neutral" else (20,)
            for top_k in breadths:
                rows.append(Candidate(
                    f"{name}_{industry_mode}_top{top_k}",
                    size_weight=size_weight,
                    momentum_weight=momentum_weight,
                    size_direction=direction,
                    momentum_lookback=lookback,
                    momentum_skip=skip,
                    top_k=top_k,
                    keep_rank=top_k * 2,
                    industry_mode=industry_mode,
                ))
    return rows


def _selection_key(row: dict[str, Any]) -> tuple[int, float, float, float]:
    metrics = row["calibration"]
    # Favor candidates with a non-catastrophic calibration drawdown, then
    # Sharpe, compounded return and finally shallower drawdown.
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
    candidates = candidate_grid()
    rows = []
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
            "signal_execution": "T-close point-in-time signal and T+1 open execution under existing costs/constraints",
            "industry_source": "broad SW1 label in the raw market snapshot dated exactly at signal_date T; missing industry is excluded",
            "industry_neutralization": "within-industry cross-sectional percentile rank per factor, then cross-industry ranking at T",
            "calibration_period": [CALIBRATION_START, CALIBRATION_END],
            "diagnostic_out_of_sample_period": [OOS_START, OOS_END],
            "full_available_period": [CALIBRATION_START, OOS_END],
            "available_execution_end": "20251231",
            "required_period_end": "20260529",
            "selection": "calibration-only Sharpe after first preferring maximum drawdown above -30%",
            "oos_caveat": "2021-2025 has been inspected in previous project experiments; it remains diagnostic rather than untouched holdout",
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
