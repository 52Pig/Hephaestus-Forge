"""Search signal-day liquidity thresholds without rebuilding execution feeds."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from constrained_backtest import run_detailed
from run_rebalance_suite import execution_paths, stream_days


CALIBRATION_START = "20180129"
CALIBRATION_END = "20201231"
OOS_START = "20210104"
OOS_END = "20251231"


@dataclass(frozen=True)
class Candidate:
    name: str
    liquidity_quantile: float
    exposure_mode: str = "none"
    exposure_floor: float = 0.35
    exposure_sensitivity: float = 4.0
    top_k: int = 20
    keep_rank: int = 40
    rebalance_every: int = 10


def candidate_grid() -> list[Candidate]:
    candidates: list[Candidate] = []
    # q=0 reproduces the already median-filtered benchmark universe. Higher
    # quantiles are additional filters within that eligible universe.
    for quantile in (0.00, 0.25, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95):
        label = f"q{int(quantile * 100)}"
        candidates.append(Candidate(f"{label}_baseline", quantile))
    for quantile in (0.00, 0.25, 0.50, 0.60, 0.70, 0.80):
        label = f"q{int(quantile * 100)}"
        candidates.append(Candidate(
            f"{label}_daily_f08_s1", quantile,
            "daily_defensive", 0.80, 1.0,
        ))
    candidates.extend([
        Candidate("q0_top10", 0.00, top_k=10, keep_rank=20),
        Candidate("q70_top10", 0.70, top_k=10, keep_rank=20),
    ])
    return list({candidate.name: candidate for candidate in candidates}.values())


def _signal_day_amounts(cache: Path, signal_date: str) -> dict[str, float]:
    codes = json.loads((cache / f"{signal_date}_codes.json").read_text(encoding="utf-8"))
    values = np.asarray(np.load(cache / "amount" / f"{signal_date}.npy", mmap_mode="r"),
                        dtype=np.float64)
    return {str(code): float(value) for code, value in zip(codes, values)}


def filtered_days(days: Iterator[dict[str, Any]], cache: Path,
                  quantile: float) -> Iterator[dict[str, Any]]:
    """Filter T amounts inside the feed's prefiltered liquidity universe."""
    if not 0.0 <= quantile < 1.0:
        raise ValueError("liquidity quantile must be in [0, 1)")
    for day in days:
        signal_date = day.get("signal_date")
        if not signal_date:
            raise ValueError("execution feed row is missing signal_date")
        amounts = _signal_day_amounts(cache, signal_date)
        valid_amounts = [amounts.get(str(code), 0.0)
                         for code in day["codes"]
                         if np.isfinite(amounts.get(str(code), 0.0))
                         and amounts.get(str(code), 0.0) > 0.0]
        threshold = float(np.quantile(valid_amounts, quantile)) if valid_amounts else 0.0
        keep = [index for index, code in enumerate(day["codes"])
                if amounts.get(str(code), 0.0) >= threshold
                and np.isfinite(day["scores"][index])]
        yield {
            **day,
            "codes": [day["codes"][index] for index in keep],
            "scores": [day["scores"][index] for index in keep],
        }


def _summary(result: dict[str, Any]) -> dict[str, Any]:
    summary = result["summary"]
    return {key: summary[key] for key in (
        "days", "final_value", "total_return", "annualized_return", "sharpe",
        "max_drawdown", "annualized_volatility", "sortino", "calmar",
        "average_exposure", "avg_turnover", "yearly_returns",
    )}


def run_interval(execution_dir: Path, cache: Path, start: str, end: str,
                 candidate: Candidate) -> dict[str, Any]:
    paths = execution_paths(execution_dir, int(start[:4]), int(end[:4]))
    days = filtered_days(
        stream_days(paths, start_date=start, end_date=end),
        cache, candidate.liquidity_quantile,
    )
    result = run_detailed(
        days, initial_cash=1_000_000.0, top_k=candidate.top_k,
        max_turnover=0.5, keep_rank=candidate.keep_rank, minimum_days=0,
        rebalance_every=candidate.rebalance_every, participation=0.1,
        commission_rate=0.0003, stamp_tax_rate=0.0005, transfer_rate=0.00001,
        exposure_mode=candidate.exposure_mode,
        exposure_floor=candidate.exposure_floor,
        exposure_sensitivity=candidate.exposure_sensitivity,
    )
    return _summary(result)


def _eligible(summary: dict[str, Any]) -> bool:
    return float(summary["max_drawdown"]) >= -0.35 and float(summary["sharpe"]) > 0.0


def _selection_key(row: dict[str, Any]) -> tuple[float, float, float]:
    summary = row["calibration"]
    return (float(summary["sharpe"]), float(summary["annualized_return"]),
            float(summary["max_drawdown"]))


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
    selected = max(eligible or rows, key=_selection_key)
    selected_candidate = Candidate(**selected["candidate"])
    print(f"selected {selected_candidate.name}; replaying full available interval", flush=True)
    full = run_interval(execution_dir, cache, CALIBRATION_START, OOS_END,
                        selected_candidate)
    under_drawdown = min(
        (row for row in rows if row["out_of_sample"]["max_drawdown"] >= -0.1131),
        key=lambda row: row["out_of_sample"]["annualized_return"], default=None,
    )
    result = {
        "protocol": {
            "source_execution_feed": str(execution_dir),
            "signal_cache": str(cache),
            "liquidity": "extra signal-date T amount quantile within the baseline low-volatility + median-liquidity universe; q=0 is the unchanged baseline; T+1 amount is never used",
            "calibration_period": [CALIBRATION_START, CALIBRATION_END],
            "out_of_sample_period": [OOS_START, OOS_END],
            "full_available_period": [CALIBRATION_START, OOS_END],
            "selection": "highest calibration Sharpe among positive-Sharpe candidates with calibration drawdown >= -35%",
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
