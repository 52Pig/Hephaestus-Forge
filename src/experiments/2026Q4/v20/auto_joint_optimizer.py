"""Joint, leakage-safe search over signal blends and mild risk overlays."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from auto_signal_optimizer import (
    CALIBRATION_END,
    CALIBRATION_START,
    OOS_END,
    OOS_START,
    SignalCandidate,
    run_interval,
)


def candidate_grid() -> list[SignalCandidate]:
    candidates = [
        SignalCandidate("baseline_none", None, False, 252, 20),
        SignalCandidate("baseline_daily_f05_s3", None, False, 252, 20,
                        "daily_defensive", 0.50, 3.0),
        SignalCandidate("baseline_daily_f06_s2", None, False, 252, 20,
                        "daily_defensive", 0.60, 2.0),
        SignalCandidate("baseline_daily_f07_s2", None, False, 252, 20,
                        "daily_defensive", 0.70, 2.0),
        SignalCandidate("baseline_daily_f08_s1", None, False, 252, 20,
                        "daily_defensive", 0.80, 1.0),
        SignalCandidate("baseline_daily_f09_s1", None, False, 252, 20,
                        "daily_defensive", 0.90, 1.0),
        SignalCandidate("baseline_rebalance_f05_s3", None, False, 252, 20,
                        "defensive", 0.50, 3.0),
        SignalCandidate("baseline_rebalance_f07_s2", None, False, 252, 20,
                        "defensive", 0.70, 2.0),
        SignalCandidate("baseline_rebalance_f08_s1", None, False, 252, 20,
                        "defensive", 0.80, 1.0),
        SignalCandidate("top10_baseline", None, False, 252, 20,
                        top_k=10, keep_rank=20),
        SignalCandidate("blend25_all_none", 0.25, False, 252, 20),
        SignalCandidate("blend25_all_daily_f06_s2", 0.25, False, 252, 20,
                        "daily_defensive", 0.60, 2.0),
        SignalCandidate("blend25_all_daily_f08_s1", 0.25, False, 252, 20,
                        "daily_defensive", 0.80, 1.0),
        SignalCandidate("blend50_positive_none", 0.50, True, 252, 20),
    ]
    return list({candidate.name: candidate for candidate in candidates}.values())


def _eligible(summary: dict[str, Any]) -> bool:
    return float(summary["max_drawdown"]) >= -0.35 and float(summary["sharpe"]) > 0.0


def _key(row: dict[str, Any]) -> tuple[float, float, float]:
    summary = row["calibration"]
    return (
        float(summary["sharpe"]),
        float(summary["annualized_return"]),
        float(summary["max_drawdown"]),
    )


def run_search(execution_dir: Path, cache: Path, output: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    candidates = candidate_grid()
    for index, candidate in enumerate(candidates, start=1):
        print(f"[{index}/{len(candidates)}] calibration {candidate.name}", flush=True)
        calibration = run_interval(execution_dir, cache, CALIBRATION_START,
                                   CALIBRATION_END, candidate)
        print(f"[{index}/{len(candidates)}] out_of_sample {candidate.name}", flush=True)
        out_of_sample = run_interval(execution_dir, cache, OOS_START, OOS_END,
                                     candidate)
        rows.append({"candidate": asdict(candidate), "calibration": calibration,
                     "out_of_sample": out_of_sample,
                     "calibration_eligible": _eligible(calibration)})
    eligible = [row for row in rows if row["calibration_eligible"]]
    selected = max(eligible or rows, key=_key)
    selected_candidate = SignalCandidate(**selected["candidate"])
    print(f"selected {selected_candidate.name}; replaying full available interval", flush=True)
    full = run_interval(execution_dir, cache, CALIBRATION_START, OOS_END,
                        selected_candidate)
    under_drawdown = min(
        (row for row in rows if row["out_of_sample"]["max_drawdown"] >= -0.1131),
        key=lambda row: row["out_of_sample"]["annualized_return"],
        default=None,
    )
    result = {
        "protocol": {
            "calibration_period": [CALIBRATION_START, CALIBRATION_END],
            "out_of_sample_period": [OOS_START, OOS_END],
            "full_available_period": [CALIBRATION_START, OOS_END],
            "selection": "highest calibration Sharpe among positive-Sharpe candidates with calibration drawdown >= -35%",
            "signal_execution": "T-close signal, T+1-open fills",
            "available_data_end": "20251231",
            "user_target": {
                "required_period": ["20180129", "20260529"],
                "minimum_final_value_multiple": 10.3,
                "minimum_annualized_return": 0.3229,
                "maximum_drawdown": -0.1131,
            },
        },
        "candidate_count": len(rows),
        "selected": {"candidate": selected["candidate"],
                     "calibration": selected["calibration"],
                     "out_of_sample": selected["out_of_sample"],
                     "full_available_period": full},
        "best_oos_return_under_11_31pct_drawdown": under_drawdown,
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
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_search(args.execution_dir, args.cache, args.output)
    selected = result["selected"]
    print(json.dumps({
        "selected": selected["candidate"],
        "calibration": {key: selected["calibration"][key]
                        for key in ("annualized_return", "sharpe", "max_drawdown")},
        "out_of_sample": {key: selected["out_of_sample"][key]
                          for key in ("annualized_return", "sharpe", "max_drawdown")},
        "full_available_period": {key: selected["full_available_period"][key]
                                   for key in ("final_value", "annualized_return", "max_drawdown")},
        "report": str(args.output), "target_met": False, "go_live": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
