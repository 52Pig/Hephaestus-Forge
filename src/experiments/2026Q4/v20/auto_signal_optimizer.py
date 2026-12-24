"""Automatically search leakage-safe low-volatility/momentum signal blends."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from constrained_backtest import run_detailed
from run_momentum_quality_sweep import adjusted_days
from run_rebalance_suite import execution_paths, stream_days


CALIBRATION_START = "20180129"
CALIBRATION_END = "20201231"
OOS_START = "20210104"
OOS_END = "20251231"


@dataclass(frozen=True)
class SignalCandidate:
    name: str
    momentum_weight: float | None
    positive_trend_only: bool
    lookback: int
    skip_recent: int
    exposure_mode: str = "none"
    exposure_floor: float = 0.35
    exposure_sensitivity: float = 4.0
    top_k: int = 20
    keep_rank: int = 40
    rebalance_every: int = 10


def candidate_grid() -> list[SignalCandidate]:
    candidates = [SignalCandidate(
        name="baseline_low_volatility_liquid",
        momentum_weight=None, positive_trend_only=False,
        lookback=252, skip_recent=20,
    )]
    for weight in (0.25, 0.50, 0.70):
        for positive in (False, True):
            suffix = "positive" if positive else "all"
            candidates.append(SignalCandidate(
                name=f"blend{int(weight * 100)}_{suffix}_252_skip20",
                momentum_weight=weight, positive_trend_only=positive,
                lookback=252, skip_recent=20,
            ))
    for lookback, skip_recent in ((20, 5), (60, 5), (60, 20), (120, 20)):
        candidates.append(SignalCandidate(
            name=f"blend50_positive_{lookback}_skip{skip_recent}",
            momentum_weight=0.50, positive_trend_only=True,
            lookback=lookback, skip_recent=skip_recent,
        ))
    for floor in (0.20, 0.30):
        candidates.append(SignalCandidate(
            name=f"blend70_positive_252_skip20_daily_floor{floor:.2f}".replace(".", ""),
            momentum_weight=0.70, positive_trend_only=True,
            lookback=252, skip_recent=20,
            exposure_mode="daily_defensive", exposure_floor=floor,
            exposure_sensitivity=6.0,
        ))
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


def run_interval(execution_dir: Path, cache: Path, start: str, end: str,
                 candidate: SignalCandidate) -> dict[str, Any]:
    paths = execution_paths(execution_dir, int(start[:4]), int(end[:4]))
    dates = json.loads((cache / "dates.json").read_text(encoding="utf-8"))
    days = stream_days(paths, start_date=start, end_date=end)
    variant = None if candidate.momentum_weight is None else {
        "momentum_weight": candidate.momentum_weight,
        "positive_trend_only": candidate.positive_trend_only,
    }
    scored_days = adjusted_days(
        days, cache, dates, variant,
        lookback=candidate.lookback, skip_recent=candidate.skip_recent,
    )
    result = run_detailed(
        scored_days,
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
    return float(summary["max_drawdown"]) >= -0.35 and float(summary["sharpe"]) > 0.0


def _selection_key(row: dict[str, Any]) -> tuple[float, float, float]:
    calibration = row["calibration"]
    return (
        float(calibration["sharpe"]),
        float(calibration["annualized_return"]),
        float(calibration["max_drawdown"]),
    )


def run_search(execution_dir: Path, cache: Path, output: Path) -> dict[str, Any]:
    candidates = candidate_grid()
    rows: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates, start=1):
        print(f"[{index}/{len(candidates)}] calibration {candidate.name}", flush=True)
        calibration = run_interval(execution_dir, cache, CALIBRATION_START,
                                   CALIBRATION_END, candidate)
        print(f"[{index}/{len(candidates)}] out_of_sample {candidate.name}", flush=True)
        out_of_sample = run_interval(execution_dir, cache, OOS_START, OOS_END,
                                     candidate)
        rows.append({
            "candidate": asdict(candidate),
            "calibration": calibration,
            "out_of_sample": out_of_sample,
            "calibration_eligible": _eligible(calibration),
        })
    eligible = [row for row in rows if row["calibration_eligible"]]
    selected = max(eligible or rows, key=_selection_key)
    selected_candidate = SignalCandidate(**selected["candidate"])
    print(f"selected {selected_candidate.name}; replaying full available interval", flush=True)
    full = run_interval(execution_dir, cache, CALIBRATION_START, OOS_END,
                        selected_candidate)
    best_oos_return = max(rows, key=lambda row: row["out_of_sample"]["annualized_return"])
    best_oos_risk = min(
        (row for row in rows if row["out_of_sample"]["max_drawdown"] >= -0.1131),
        key=lambda row: row["out_of_sample"]["annualized_return"],
        default=None,
    )
    result = {
        "protocol": {
            "execution_feed": str(execution_dir),
            "feature_cache": str(cache),
            "calibration_period": [CALIBRATION_START, CALIBRATION_END],
            "out_of_sample_period": [OOS_START, OOS_END],
            "full_available_period": [CALIBRATION_START, OOS_END],
            "selection": "highest calibration Sharpe among positive-Sharpe candidates with calibration drawdown >= -35%",
            "momentum": "signal-date close return, with recent period skipped; no future date is read",
            "execution": "T-close signal, T+1-open fills, costs and constraints enabled",
            "available_data_end": "20251231",
            "user_target": {
                "required_period": ["20180129", "20260529"],
                "minimum_final_value_multiple": 10.3,
                "minimum_annualized_return": 0.3229,
                "maximum_drawdown": -0.1131,
            },
        },
        "candidate_count": len(rows),
        "selected": {
            "candidate": selected["candidate"],
            "calibration": selected["calibration"],
            "out_of_sample": selected["out_of_sample"],
            "full_available_period": full,
        },
        "best_oos_annualized_return": best_oos_return,
        "best_oos_return_under_11_31pct_drawdown": best_oos_risk,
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
