"""Walk-forward search for market-state-conditioned momentum/reversal signals."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from constrained_backtest import run_detailed
from ranking_baseline import percentile_rank
from run_rebalance_suite import execution_paths, stream_days


CALIBRATION_START = "20180129"
CALIBRATION_END = "20201231"
OOS_START = "20210104"
OOS_END = "20251231"


@dataclass(frozen=True)
class Candidate:
    name: str
    mode: str
    low_vol_weight: float = 0.5
    factor_weight: float = 0.5
    lookback: int = 20
    skip_recent: int = 0
    market_return_threshold: float = 0.0
    breadth_threshold: float = 0.5
    top_k: int = 20
    keep_rank: int = 40
    rebalance_every: int = 10
    exposure_mode: str = "none"
    exposure_floor: float = 0.35
    exposure_sensitivity: float = 4.0


def candidate_grid() -> list[Candidate]:
    return [
        Candidate("low_vol_baseline", "baseline", 1.0, 0.0),
        Candidate("static_momentum_20", "momentum"),
        Candidate("static_reversal_20", "reversal"),
        Candidate("switch_market_return0", "market_switch"),
        Candidate("switch_market_return2", "market_switch",
                  market_return_threshold=0.02),
        Candidate("switch_breadth50", "breadth_switch"),
        Candidate("switch_joint0_50", "joint_switch"),
        Candidate("switch_joint2_55", "joint_switch",
                  market_return_threshold=0.02, breadth_threshold=0.55),
        Candidate("switch_joint0_50_defensive", "joint_switch",
                  exposure_mode="daily_defensive", exposure_floor=0.8,
                  exposure_sensitivity=1.0),
    ]


def _prices(cache: Path, date: str) -> dict[str, float]:
    codes = json.loads((cache / f"{date}_codes.json").read_text(encoding="utf-8"))
    close = np.asarray(np.load(cache / "close" / f"{date}.npy", mmap_mode="r"),
                       dtype=np.float64)
    return {str(code): float(value) for code, value in zip(codes, close)
            if np.isfinite(value) and value > 0}


def trailing_returns(cache: Path, dates: list[str], signal_index: int,
                     codes: list[str], lookback: int,
                     skip_recent: int = 0) -> dict[str, float]:
    """Return using only close prices at or before the signal date."""
    if lookback <= 0 or not 0 <= skip_recent < lookback:
        raise ValueError("lookback must be positive and skip_recent in [0, lookback)")
    if signal_index < lookback:
        return {}
    start = _prices(cache, dates[signal_index - lookback])
    end = _prices(cache, dates[signal_index - skip_recent])
    return {str(code): end[str(code)] / start[str(code)] - 1.0
            for code in codes if str(code) in start and str(code) in end}


def _risk_on(day: dict[str, Any], candidate: Candidate) -> bool | None:
    regime = day.get("market_regime")
    if not isinstance(regime, dict):
        return None
    try:
        market_return = float(regime["return_20"])
        breadth = float(regime["breadth_20"])
    except (KeyError, TypeError, ValueError):
        return None
    if not np.isfinite(market_return) or not np.isfinite(breadth):
        return None
    if candidate.mode == "market_switch":
        return market_return >= candidate.market_return_threshold
    if candidate.mode == "breadth_switch":
        return breadth >= candidate.breadth_threshold
    if candidate.mode == "joint_switch":
        return (market_return >= candidate.market_return_threshold
                and breadth >= candidate.breadth_threshold)
    return True


def score_day(day: dict[str, Any], cache: Path, dates: list[str],
              date_index: dict[str, int], candidate: Candidate) -> dict[str, Any]:
    """Construct factor scores from T-close and older information only."""
    if candidate.mode not in {"baseline", "momentum", "reversal", "market_switch",
                              "breadth_switch", "joint_switch"}:
        raise ValueError("unsupported regime-conditioned signal mode")
    if candidate.mode == "baseline":
        return day
    if candidate.low_vol_weight < 0 or candidate.factor_weight < 0:
        raise ValueError("factor weights must be non-negative")
    if candidate.low_vol_weight + candidate.factor_weight <= 0:
        raise ValueError("at least one factor weight must be positive")
    codes = [str(code) for code in day["codes"]]
    low_vol = np.asarray(day["scores"], dtype=np.float64)
    if low_vol.shape != (len(codes),):
        raise ValueError("day codes and scores have different lengths")
    signal_date = day.get("signal_date")
    if signal_date not in date_index:
        raise ValueError("execution row has no valid signal_date")
    returns = trailing_returns(cache, dates, date_index[signal_date], codes,
                               candidate.lookback, candidate.skip_recent)
    momentum = np.asarray([returns.get(code, np.nan) for code in codes], dtype=np.float64)
    valid = np.isfinite(low_vol) & np.isfinite(momentum)
    low_vol_rank = percentile_rank(low_vol, valid)
    momentum_rank = percentile_rank(momentum, valid)
    if candidate.mode == "reversal":
        factor_rank = 1.0 - momentum_rank
    elif candidate.mode == "momentum":
        factor_rank = momentum_rank
    else:
        risk_on = _risk_on(day, candidate)
        if risk_on is None:
            # Missing regime information disables the conditional factor rather
            # than guessing the state or reading a later observation.
            factor_rank = np.full(len(codes), np.nan)
            valid[:] = False
        else:
            factor_rank = momentum_rank if risk_on else 1.0 - momentum_rank
    total_weight = candidate.low_vol_weight + candidate.factor_weight
    scores = (candidate.low_vol_weight * np.nan_to_num(low_vol_rank, nan=0.0)
              + candidate.factor_weight * np.nan_to_num(factor_rank, nan=0.0)) / total_weight
    scores[~valid] = np.nan
    return {**day, "scores": scores.tolist()}


def _summarize(result: dict[str, Any]) -> dict[str, Any]:
    summary = result["summary"]
    keys = ("days", "final_value", "total_return", "annualized_return", "sharpe",
            "max_drawdown", "annualized_volatility", "sortino", "calmar",
            "average_exposure", "avg_turnover", "yearly_returns")
    return {key: summary[key] for key in keys}


def run_interval(execution_dir: Path, cache: Path, start: str, end: str,
                 candidate: Candidate) -> dict[str, Any]:
    paths = execution_paths(execution_dir, int(start[:4]), int(end[:4]))
    dates = json.loads((cache / "dates.json").read_text(encoding="utf-8"))
    date_index = {date: index for index, date in enumerate(dates)}

    def days() -> Iterator[dict[str, Any]]:
        for day in stream_days(paths, start_date=start, end_date=end):
            yield score_day(day, cache, dates, date_index, candidate)

    result = run_detailed(
        days(), initial_cash=1_000_000.0, top_k=candidate.top_k,
        max_turnover=.5, keep_rank=candidate.keep_rank, minimum_days=0,
        rebalance_every=candidate.rebalance_every, participation=.1,
        commission_rate=.0003, stamp_tax_rate=.0005, transfer_rate=.00001,
        exposure_mode=candidate.exposure_mode,
        exposure_floor=candidate.exposure_floor,
        exposure_sensitivity=candidate.exposure_sensitivity,
    )
    return _summarize(result)


def _eligible(summary: dict[str, Any]) -> bool:
    return summary["sharpe"] > 0.0 and summary["max_drawdown"] > -.35


def run_search(execution_dir: Path, cache: Path, output: Path) -> dict[str, Any]:
    candidates = candidate_grid()
    rows = []
    for number, candidate in enumerate(candidates, start=1):
        print(f"[{number}/{len(candidates)}] calibration {candidate.name}", flush=True)
        calibration = run_interval(execution_dir, cache, CALIBRATION_START,
                                   CALIBRATION_END, candidate)
        print(f"[{number}/{len(candidates)}] out_of_sample {candidate.name}", flush=True)
        oos = run_interval(execution_dir, cache, OOS_START, OOS_END, candidate)
        rows.append({"candidate": asdict(candidate), "calibration": calibration,
                     "out_of_sample": oos,
                     "calibration_eligible": _eligible(calibration)})
    eligible = [row for row in rows if row["calibration_eligible"]]
    selected = max(eligible or rows,
                   key=lambda row: (row["calibration"]["sharpe"],
                                    row["calibration"]["annualized_return"],
                                    row["calibration"]["max_drawdown"]))
    chosen = Candidate(**selected["candidate"])
    print(f"selected {chosen.name}; replaying full available interval", flush=True)
    full = run_interval(execution_dir, cache, CALIBRATION_START, OOS_END, chosen)
    oos = selected["out_of_sample"]
    metrics_met = (oos["annualized_return"] > .30
                   and oos["max_drawdown"] > -.12 and oos["sharpe"] > 1.0)
    report = {
        "protocol": {
            "signal_execution": "T-close signal and past-only regime; T+1 open execution",
            "regime_fields": "return_20 and breadth_20 computed at the signal date",
            "calibration_period": [CALIBRATION_START, CALIBRATION_END],
            "out_of_sample_period": [OOS_START, OOS_END],
            "full_available_period": [CALIBRATION_START, OOS_END],
            "available_data_end": "20251231",
            "required_end_date": "20260529",
            "target": {"annualized_return_gt": .30,
                       "maximum_drawdown_gt": -.12, "sharpe_gt": 1.0},
            "selection": "highest calibration Sharpe among positive-Sharpe candidates with drawdown above -35%",
        },
        "candidate_count": len(rows),
        "selected": {"candidate": selected["candidate"],
                     "calibration": selected["calibration"],
                     "out_of_sample": oos,
                     "full_available_period": full},
        "best_oos": max(rows, key=lambda row: row["out_of_sample"]["annualized_return"]),
        "oos_target_metrics_met": metrics_met,
        "target_met": False,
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_search(args.execution_dir, args.cache, args.output)
    selected = report["selected"]
    print(json.dumps({
        "selected": selected["candidate"],
        "calibration": {key: selected["calibration"][key]
                        for key in ("annualized_return", "max_drawdown", "sharpe")},
        "out_of_sample": {key: selected["out_of_sample"][key]
                          for key in ("annualized_return", "max_drawdown", "sharpe")},
        "full_available_period": {key: selected["full_available_period"][key]
                                  for key in ("annualized_return", "max_drawdown", "sharpe")},
        "best_oos_candidate": report["best_oos"]["candidate"]["name"],
        "oos_target_metrics_met": report["oos_target_metrics_met"],
        "target_met": report["target_met"], "go_live": report["go_live"],
        "report": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
