"""Leakage-safe search over cross-sectional momentum, reversal and low-vol factors."""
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
    low_vol_weight: float = 1.0
    momentum_weight: float = 0.0
    reversal_weight: float = 0.0
    liquidity_weight: float = 0.0
    momentum_lookback: int = 120
    momentum_skip: int = 20
    reversal_lookback: int = 5
    positive_trend_only: bool = False
    top_k: int = 20
    keep_rank: int = 40
    rebalance_every: int = 10
    exposure_mode: str = "none"
    exposure_floor: float = 0.35
    exposure_sensitivity: float = 4.0


def candidate_grid() -> list[Candidate]:
    """A predeclared compact grid; calibration alone selects the candidate."""
    return [
        Candidate("low_vol_baseline"),
        Candidate("lowvol75_mom25_60d", .75, .25, momentum_lookback=60,
                   momentum_skip=5),
        Candidate("lowvol50_mom50_60d", .50, .50, momentum_lookback=60,
                   momentum_skip=5),
        Candidate("lowvol50_mom50_120d", .50, .50, momentum_lookback=120,
                   momentum_skip=20),
        Candidate("lowvol30_mom70_120d", .30, .70, momentum_lookback=120,
                   momentum_skip=20),
        Candidate("lowvol50_mom50_252d", .50, .50, momentum_lookback=252,
                   momentum_skip=20),
        Candidate("lowvol50_rev50_5d", .50, reversal_weight=.50),
        Candidate("lowvol30_rev70_5d", .30, reversal_weight=.70),
        Candidate("lowvol50_mom30_rev20", .50, .30, .20,
                   momentum_lookback=120, momentum_skip=20),
        Candidate("lowvol40_mom40_rev20", .40, .40, .20,
                   momentum_lookback=60, momentum_skip=5),
        Candidate("lowvol40_mom40_liq20", .40, .40, liquidity_weight=.20,
                   momentum_lookback=120, momentum_skip=20),
        Candidate("lowvol50_mom50_positive120", .50, .50,
                   momentum_lookback=120, momentum_skip=20,
                   positive_trend_only=True),
        Candidate("lowvol50_mom30_rev20_defensive", .50, .30, .20,
                   momentum_lookback=120, momentum_skip=20,
                   exposure_mode="daily_defensive", exposure_floor=.35,
                   exposure_sensitivity=4.0),
    ]


def _price_map(cache: Path, date: str) -> dict[str, float]:
    codes = json.loads((cache / f"{date}_codes.json").read_text(encoding="utf-8"))
    close = np.asarray(np.load(cache / "close" / f"{date}.npy", mmap_mode="r"),
                       dtype=np.float64)
    return {str(code): float(value) for code, value in zip(codes, close)
            if np.isfinite(value) and value > 0}


def trailing_return(cache: Path, dates: list[str], signal_index: int,
                    codes: list[str], lookback: int, skip_recent: int = 0
                    ) -> dict[str, float]:
    """Return a trailing T-known return; both endpoints are on/before T."""
    if lookback <= 0 or not 0 <= skip_recent < lookback:
        raise ValueError("lookback must be positive and skip_recent in [0, lookback)")
    if signal_index < lookback:
        return {}
    end = _price_map(cache, dates[signal_index - skip_recent])
    start = _price_map(cache, dates[signal_index - lookback])
    result = {}
    for code in codes:
        first, last = start.get(str(code)), end.get(str(code))
        if first is not None and last is not None:
            result[str(code)] = last / first - 1.0
    return result


def _liquidity_map(cache: Path, signal_date: str) -> dict[str, float]:
    codes = json.loads((cache / f"{signal_date}_codes.json").read_text(encoding="utf-8"))
    amount = np.asarray(np.load(cache / "amount" / f"{signal_date}.npy", mmap_mode="r"),
                        dtype=np.float64)
    return {str(code): float(value) for code, value in zip(codes, amount)
            if np.isfinite(value) and value > 0}


def score_day(day: dict[str, Any], cache: Path, date_index: dict[str, int],
              candidate: Candidate, dates: list[str] | None = None) -> dict[str, Any]:
    """Replace T-date scores using only close/amount data known by signal date."""
    base = np.asarray(day["scores"], dtype=np.float64)
    codes = [str(code) for code in day["codes"]]
    if base.shape != (len(codes),):
        raise ValueError("day codes and scores have different lengths")
    signal_date = day.get("signal_date")
    if not signal_date or signal_date not in date_index:
        raise ValueError("execution row has no valid signal_date")
    weights = (candidate.low_vol_weight, candidate.momentum_weight,
               candidate.reversal_weight, candidate.liquidity_weight)
    if any(weight < 0 for weight in weights) or sum(weights) <= 0:
        raise ValueError("factor weights must be non-negative with a positive sum")
    ordered_dates = dates if dates is not None else sorted(date_index, key=date_index.get)
    valid = np.isfinite(base)
    features: list[tuple[float, dict[str, float]]] = []

    if candidate.low_vol_weight:
        features.append((candidate.low_vol_weight,
                         {code: float(value) for code, value in zip(codes, base)
                          if np.isfinite(value)}))

    momentum: dict[str, float] = {}
    if candidate.momentum_weight or candidate.positive_trend_only:
        momentum = trailing_return(cache, ordered_dates,
                                   date_index[signal_date], codes,
                                   candidate.momentum_lookback,
                                   candidate.momentum_skip)
        if candidate.momentum_weight:
            features.append((candidate.momentum_weight, momentum))
        if candidate.positive_trend_only:
            valid &= np.asarray([momentum.get(code, np.nan) > 0.0 for code in codes])

    if candidate.reversal_weight:
        reversal = trailing_return(cache, ordered_dates,
                                   date_index[signal_date], codes,
                                   candidate.reversal_lookback, 0)
        features.append((candidate.reversal_weight,
                         {code: -value for code, value in reversal.items()}))

    if candidate.liquidity_weight:
        amount = _liquidity_map(cache, signal_date)
        features.append((candidate.liquidity_weight,
                         {code: float(np.log1p(value)) for code, value in amount.items()}))

    ranks = []
    for weight, values in features:
        vector = np.asarray([values.get(code, np.nan) for code in codes], dtype=np.float64)
        valid &= np.isfinite(vector)
        ranks.append((weight, percentile_rank(vector, np.isfinite(vector))))

    scores = np.full(len(codes), np.nan, dtype=np.float64)
    total_weight = sum(weight for weight, _ in ranks)
    if total_weight > 0:
        combined = sum(weight * np.nan_to_num(rank, nan=0.0)
                       for weight, rank in ranks) / total_weight
        scores[valid] = combined[valid]
    return {**day, "scores": scores.tolist()}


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
    dates = json.loads((cache / "dates.json").read_text(encoding="utf-8"))
    date_index = {date: index for index, date in enumerate(dates)}

    def adjusted_days() -> Iterator[dict[str, Any]]:
        for day in stream_days(paths, start_date=start, end_date=end):
            yield score_day(day, cache, date_index, candidate, dates)

    result = run_detailed(
        adjusted_days(), initial_cash=1_000_000.0, top_k=candidate.top_k,
        max_turnover=.5, keep_rank=candidate.keep_rank, minimum_days=0,
        rebalance_every=candidate.rebalance_every, participation=.1,
        commission_rate=.0003, stamp_tax_rate=.0005, transfer_rate=.00001,
        exposure_mode=candidate.exposure_mode,
        exposure_floor=candidate.exposure_floor,
        exposure_sensitivity=candidate.exposure_sensitivity,
    )
    return _summary(result)


def _eligible(summary: dict[str, Any]) -> bool:
    return (float(summary["sharpe"]) > 0.0
            and float(summary["max_drawdown"]) > -.35)


def run_search(execution_dir: Path, cache: Path, output: Path) -> dict[str, Any]:
    rows = []
    candidates = candidate_grid()
    for index, candidate in enumerate(candidates, start=1):
        print(f"[{index}/{len(candidates)}] calibration {candidate.name}", flush=True)
        calibration = run_interval(execution_dir, cache, CALIBRATION_START,
                                   CALIBRATION_END, candidate)
        print(f"[{index}/{len(candidates)}] out_of_sample {candidate.name}", flush=True)
        oos = run_interval(execution_dir, cache, OOS_START, OOS_END, candidate)
        rows.append({"candidate": asdict(candidate), "calibration": calibration,
                     "out_of_sample": oos,
                     "calibration_eligible": _eligible(calibration)})
    eligible = [row for row in rows if row["calibration_eligible"]]
    selected = max(eligible or rows,
                   key=lambda row: (row["calibration"]["sharpe"],
                                    row["calibration"]["annualized_return"],
                                    row["calibration"]["max_drawdown"]))
    candidate = Candidate(**selected["candidate"])
    print(f"selected {candidate.name}; replaying full available interval", flush=True)
    full = run_interval(execution_dir, cache, CALIBRATION_START, OOS_END, candidate)
    oos = selected["out_of_sample"]
    oos_thresholds_met = (oos["annualized_return"] > .30
                          and oos["max_drawdown"] > -.12 and oos["sharpe"] > 1.0)
    result = {
        "protocol": {
            "signal_execution": "T-close signal, T+1-open fill; factors read only signal-date and older data",
            "factor_definition": "cross-sectional percentile ranks of baseline low volatility, trailing momentum, short-term reversal and signal-date traded amount",
            "calibration_period": [CALIBRATION_START, CALIBRATION_END],
            "out_of_sample_period": [OOS_START, OOS_END],
            "full_available_period": [CALIBRATION_START, OOS_END],
            "available_data_end": "20251231",
            "required_user_period_end": "20260529",
            "target": {"annualized_return_gt": .30,
                       "max_drawdown_gt": -.12, "sharpe_gt": 1.0},
            "selection": "highest calibration Sharpe among candidates with positive Sharpe and drawdown above -35%; otherwise highest calibration Sharpe",
        },
        "candidate_count": len(rows),
        "selected": {"candidate": selected["candidate"],
                     "calibration": selected["calibration"],
                     "out_of_sample": oos,
                     "full_available_period": full},
        "best_oos": max(rows, key=lambda row: row["out_of_sample"]["annualized_return"]),
        "oos_target_metrics_met": oos_thresholds_met,
        "target_met": False,
        "go_live": False,
        "candidates": rows,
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
                                  for key in ("annualized_return", "sharpe", "max_drawdown")},
        "best_oos_candidate": result["best_oos"]["candidate"]["name"],
        "oos_target_metrics_met": result["oos_target_metrics_met"],
        "target_met": result["target_met"], "go_live": result["go_live"],
        "report": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
