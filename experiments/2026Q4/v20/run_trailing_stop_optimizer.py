"""Evaluate past-close trailing stops on a fixed signal family grid."""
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


def candidate_grid() -> list[tuple[Candidate, float | None]]:
    signals = [
        Candidate("baseline_lowvol_liquid"),
        Candidate("largecap35_momentum15", size_weight=0.35,
                  momentum_weight=0.15, size_direction="large"),
        Candidate("largecap50_momentum50", size_weight=0.50,
                  momentum_weight=0.50, size_direction="large"),
        Candidate("largecap75_momentum25_60", size_weight=0.75,
                  momentum_weight=0.25, size_direction="large",
                  momentum_lookback=60, momentum_skip=5),
        Candidate("baseline50_momentum50_20", momentum_weight=0.50,
                  momentum_lookback=20, momentum_skip=5),
    ]
    stops: tuple[float | None, ...] = (None, 0.05, 0.08, 0.10, 0.15)
    return [(signal, stop) for signal in signals for stop in stops]


def _key(row: dict[str, Any]) -> tuple[int, float, float, float]:
    summary = row["calibration"]
    # A calibration drawdown cap is applied before Sharpe so the stop search
    # cannot select an unconstrained high-volatility winner.
    risk_compatible = int(summary["max_drawdown"] > -0.18)
    return (risk_compatible, float(summary["sharpe"]),
            float(summary["annualized_return"]),
            float(summary["max_drawdown"]))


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
    for index, (candidate, stop) in enumerate(candidates, start=1):
        name = f"{candidate.name}_stop_{'off' if stop is None else f'{stop:.2f}'}"
        print(f"[{index}/{len(candidates)}] calibration {name}", flush=True)
        calibration = run_interval(execution_dir, cache, candidate,
                                   CALIBRATION_START, CALIBRATION_END,
                                   provider, stop)
        print(f"[{index}/{len(candidates)}] diagnostic OOS {name}", flush=True)
        oos = run_interval(execution_dir, cache, candidate,
                           OOS_START, OOS_END, provider, stop)
        rows.append({"candidate": asdict(candidate),
                     "trailing_stop_pct": stop,
                     "calibration": calibration,
                     "out_of_sample": oos})
    selected = max(rows, key=_key)
    candidate = Candidate(**selected["candidate"])
    print("selected; replaying full available interval", flush=True)
    full = run_interval(execution_dir, cache, candidate,
                        CALIBRATION_START, OOS_END, provider,
                        selected["trailing_stop_pct"])
    report = {
        "protocol": {
            "signal_execution": "T-close signal and last completed close; T+1 opening execution",
            "trailing_stop": "high watermark of completed-session closes; a breach is sold at the next opening bar",
            "calibration_period": [CALIBRATION_START, CALIBRATION_END],
            "diagnostic_out_of_sample_period": [OOS_START, OOS_END],
            "full_available_period": [CALIBRATION_START, OOS_END],
            "available_execution_end": "20251231",
            "required_period_end": "20260529",
            "selection": "calibration-only Sharpe after requiring drawdown above -18% when available",
            "target": {"annualized_return_gt": 0.30,
                       "max_drawdown_gt": -0.12, "sharpe_gt": 1.0},
        },
        "candidate_count": len(rows),
        "selected": {"candidate": selected["candidate"],
                     "trailing_stop_pct": selected["trailing_stop_pct"],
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
    metrics = ("annualized_return", "sharpe", "max_drawdown")
    print(json.dumps({
        "selected": chosen["candidate"],
        "trailing_stop_pct": chosen["trailing_stop_pct"],
        "calibration": {key: chosen["calibration"][key] for key in metrics},
        "out_of_sample": {key: chosen["out_of_sample"][key] for key in metrics},
        "full_available": {key: chosen["full_available_period"][key] for key in metrics},
        "target_checks": report["full_target_checks"],
        "target_met": report["target_met"],
        "go_live": report["go_live"],
        "report": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
