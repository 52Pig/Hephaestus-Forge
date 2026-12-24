"""Calibrate a momentum/low-volatility blend, then test it out of sample.

Signals use only closes known at signal date T and execute through the existing
T+1-open feed and A-share execution simulator.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.parent / "v19"))

from constrained_backtest import run_detailed
from ranking_baseline import percentile_rank
from run_rebalance_suite import execution_paths, stream_days


CALIBRATION_START = "20180129"
CALIBRATION_END = "20201231"
OOS_START = "20210104"
OOS_END = "20251231"
LOOKBACK_DAYS = 252
SKIP_RECENT_DAYS = 20
TOP_K = 20
REBALANCE_EVERY = 10
MAX_DRAWDOWN_FOR_SELECTION = -0.25

VARIANTS = {
    "baseline_low_volatility_liquid": None,
    "balanced_momentum_low_volatility": {"momentum_weight": 0.50, "positive_trend_only": False},
    "trend_filtered_blend": {"momentum_weight": 0.50, "positive_trend_only": True},
    "momentum_dominant_trend_filtered": {"momentum_weight": 0.70, "positive_trend_only": True},
}


def _price_map(cache: Path, date: str) -> dict[str, float]:
    """Load positive signal-date closes indexed by stock code."""
    codes = json.loads((cache / f"{date}_codes.json").read_text(encoding="utf-8"))
    close = np.asarray(np.load(cache / "close" / f"{date}.npy", mmap_mode="r"), dtype=np.float64)
    return {str(code): float(value) for code, value in zip(codes, close)
            if np.isfinite(value) and value > 0}


def momentum_returns(cache: Path, dates: list[str], signal_index: int,
                     codes: list[str], lookback: int = LOOKBACK_DAYS,
                     skip_recent: int = SKIP_RECENT_DAYS) -> dict[str, float]:
    """Return skip-month momentum known at T; no dates after T are accessed."""
    if lookback <= 1 or not 0 <= skip_recent < lookback:
        raise ValueError("lookback must exceed one and skip_recent must be in [0, lookback)")
    if signal_index < lookback:
        return {}
    old_prices = _price_map(cache, dates[signal_index - lookback])
    recent_prices = _price_map(cache, dates[signal_index - skip_recent])
    result = {}
    for code in codes:
        old = old_prices.get(str(code))
        recent = recent_prices.get(str(code))
        if old is not None and recent is not None:
            result[str(code)] = recent / old - 1.0
    return result


def combine_scores(codes: list[str], low_volatility_scores: list[float],
                   momentum_by_code: dict[str, float], momentum_weight: float,
                   positive_trend_only: bool = False) -> list[float]:
    """Blend same-date cross-sectional momentum and low-volatility ranks."""
    if not 0.0 <= momentum_weight <= 1.0:
        raise ValueError("momentum_weight must be in [0, 1]")
    low_vol = np.asarray(low_volatility_scores, dtype=np.float64)
    if low_vol.shape != (len(codes),):
        raise ValueError("codes and low-volatility scores must have equal length")
    momentum = np.asarray([momentum_by_code.get(str(code), np.nan) for code in codes],
                          dtype=np.float64)
    valid = np.isfinite(low_vol) & np.isfinite(momentum)
    if positive_trend_only:
        valid &= momentum > 0.0
    low_vol_rank = percentile_rank(low_vol, valid)
    momentum_rank = percentile_rank(momentum, valid)
    combined = ((1.0 - momentum_weight) * np.nan_to_num(low_vol_rank, nan=0.0)
                + momentum_weight * np.nan_to_num(momentum_rank, nan=0.0))
    combined[~valid] = np.nan
    return combined.tolist()


def adjusted_days(days, cache: Path, dates: list[str], variant: dict | None,
                  lookback: int = LOOKBACK_DAYS,
                  skip_recent: int = SKIP_RECENT_DAYS):
    """Yield baseline or blended scores while preserving T+1 execution bars."""
    if variant is None:
        yield from days
        return
    date_index = {date: index for index, date in enumerate(dates)}
    for day in days:
        signal_date = day.get("signal_date")
        if signal_date not in date_index:
            trade_index = date_index.get(day["date"])
            signal_date = dates[trade_index - 1] if trade_index is not None and trade_index > 0 else None
        signal_index = date_index.get(signal_date) if signal_date is not None else None
        returns = (momentum_returns(cache, dates, signal_index, day["codes"], lookback, skip_recent)
                   if signal_index is not None else {})
        yield {**day, "scores": combine_scores(
            day["codes"], day["scores"], returns,
            variant["momentum_weight"], variant["positive_trend_only"],
        )}


def _interval_days(execution_dir: Path, start: str, end: str, cache: Path,
                   variant: dict | None, lookback: int, skip_recent: int):
    paths = execution_paths(execution_dir, int(start[:4]), int(end[:4]))
    dates = json.loads((cache / "dates.json").read_text(encoding="utf-8"))
    days = (day for day in stream_days(paths) if start <= day["date"] <= end)
    yield from adjusted_days(days, cache, dates, variant, lookback, skip_recent)


def run_interval(execution_dir: Path, cache: Path, start: str, end: str,
                 variant: dict | None, stress: bool = False,
                 lookback: int = LOOKBACK_DAYS,
                 skip_recent: int = SKIP_RECENT_DAYS) -> dict:
    """Run one cash-continuous interval with fixed portfolio/execution rules."""
    result = run_detailed(
        _interval_days(execution_dir, start, end, cache, variant, lookback, skip_recent),
        initial_cash=1_000_000.0,
        top_k=TOP_K,
        max_turnover=0.5,
        keep_rank=TOP_K,
        minimum_days=0,
        rebalance_every=REBALANCE_EVERY,
        participation=0.05 if stress else 0.1,
        commission_rate=0.0006 if stress else 0.0003,
        stamp_tax_rate=0.001 if stress else 0.0005,
        transfer_rate=0.00002 if stress else 0.00001,
    )
    return result["summary"]


def select_variant(calibration: dict[str, dict]) -> str:
    """Pick calibration Sharpe under a predeclared 25% drawdown limit."""
    eligible = [name for name, summary in calibration.items()
                if summary["max_drawdown"] >= MAX_DRAWDOWN_FOR_SELECTION]
    pool = eligible or list(calibration)
    return max(pool, key=lambda name: (calibration[name]["sharpe"], name))


def run_sweep(execution_dir: Path, cache: Path, output: Path,
              lookback: int = LOOKBACK_DAYS,
              skip_recent: int = SKIP_RECENT_DAYS) -> dict:
    """Calibrate on 2018-2020 and freeze the choice for 2021-2025 OOS."""
    calibration = {
        name: run_interval(execution_dir, cache, CALIBRATION_START, CALIBRATION_END,
                           variant, lookback=lookback, skip_recent=skip_recent)
        for name, variant in VARIANTS.items()
    }
    selected_name = select_variant(calibration)
    selected = VARIANTS[selected_name]
    out_of_sample = {
        "baseline_standard": run_interval(execution_dir, cache, OOS_START, OOS_END, None),
        "baseline_stress": run_interval(execution_dir, cache, OOS_START, OOS_END, None, stress=True),
        "selected_standard": run_interval(execution_dir, cache, OOS_START, OOS_END, selected,
                                           lookback=lookback, skip_recent=skip_recent),
        "selected_stress": run_interval(execution_dir, cache, OOS_START, OOS_END, selected,
                                         stress=True, lookback=lookback, skip_recent=skip_recent),
    }
    full_replay = {
        "start": CALIBRATION_START,
        "end": OOS_END,
        "standard": run_interval(execution_dir, cache, CALIBRATION_START, OOS_END, selected,
                                 lookback=lookback, skip_recent=skip_recent),
        "stress": run_interval(execution_dir, cache, CALIBRATION_START, OOS_END, selected,
                               stress=True, lookback=lookback, skip_recent=skip_recent),
    }
    report = {
        "protocol": {
            "calibration_period": [CALIBRATION_START, CALIBRATION_END],
            "out_of_sample_period": [OOS_START, OOS_END],
            "signal_execution": "T-close information, T+1-open fills",
            "momentum": f"{lookback}-trading-day return, skipping the most recent {skip_recent} days",
            "base_universe": "current signal-day low-volatility/liquidity-filtered universe",
            "top_k": TOP_K,
            "rebalance_every": REBALANCE_EVERY,
            "selection_rule": "highest calibration Sharpe with max drawdown >= -25%; otherwise highest Sharpe",
            "user_target": {"final_value_multiple": 10.3, "annualized_return": 0.3229,
                            "max_drawdown_floor": -0.1131,
                            "required_period": ["20180129", "20260529"]},
            "available_data_end": "20251231",
        },
        "calibration": calibration,
        "selected_variant": selected_name,
        "selected_parameters": selected,
        "out_of_sample": out_of_sample,
        "full_historical_replay": full_replay,
        "target_met": False,
        "go_live": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lookback", type=int, default=LOOKBACK_DAYS)
    parser.add_argument("--skip-recent", type=int, default=SKIP_RECENT_DAYS)
    args = parser.parse_args()
    report = run_sweep(args.execution_dir, args.cache, args.output,
                       args.lookback, args.skip_recent)
    compact = {"selected_variant": report["selected_variant"],
               "calibration": {name: {key: summary[key] for key in
                                      ("annualized_return", "sharpe", "max_drawdown")}
                               for name, summary in report["calibration"].items()},
               "out_of_sample": {name: {key: summary[key] for key in
                                         ("annualized_return", "sharpe", "max_drawdown")}
                                 for name, summary in report["out_of_sample"].items()},
               "full_historical_replay": {name: {key: report["full_historical_replay"][name][key]
                                                  for key in ("annualized_return", "sharpe", "max_drawdown")}
                                          for name in ("standard", "stress")},
               "report": str(args.output), "target_met": False, "go_live": False}
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
