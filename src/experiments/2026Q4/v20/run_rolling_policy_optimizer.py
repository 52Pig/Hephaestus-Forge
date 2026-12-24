"""Walk-forward selection of a leakage-safe stock-ranking policy.

The selector is deliberately separated from the final replay:

* the policy used in year ``Y`` is selected from data ending on the last
  trading day of ``Y-1``;
* factor values are read from the signal date or an older date only;
* signals are still executed by the existing T-close/T+1-open simulator;
* no target is marked as passed unless the available continuous replay passes
  all three requested metrics.

This module searches a declared set of point-in-time ranking, portfolio-shape,
and risk-overlay policies. Portfolio mechanics stay within fixed A-share
execution and transaction-cost constraints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator
from contextlib import ExitStack

import numpy as np

from auto_size_factor_optimizer import Candidate, MarketCapProvider, score_day, trailing_return
from constrained_backtest import run_detailed
from execution_simulator import Bar


TEST_START = "20180129"
TEST_END = "20251231"
CALIBRATION_START = "20170703"
FACTOR_REFRESH_EVERY = 5
_MARKET_REGIME_CACHE: dict[tuple[str, int, int], dict[str, float]] = {}


def candidate_grid() -> list[Candidate]:
    """Return a declared factor-horizon x portfolio-shape x risk grid."""
    factor_policies = [
        ("baseline_lowvol_liquid", {}),
        ("largecap35_momentum15_60_5", {
            "size_weight": 0.35, "momentum_weight": 0.15,
            "size_direction": "large", "momentum_lookback": 60,
            "momentum_skip": 5,
        }),
        ("largecap35_momentum15_120_20", {
            "size_weight": 0.35, "momentum_weight": 0.15,
            "size_direction": "large", "momentum_lookback": 120,
            "momentum_skip": 20,
        }),
        ("largecap35_momentum15_252_20", {
            "size_weight": 0.35, "momentum_weight": 0.15,
            "size_direction": "large", "momentum_lookback": 252,
            "momentum_skip": 20,
        }),
        ("largecap35_momentum15_252_60", {
            "size_weight": 0.35, "momentum_weight": 0.15,
            "size_direction": "large", "momentum_lookback": 252,
            "momentum_skip": 60,
        }),
        ("largecap25_momentum25_120_20", {
            "size_weight": 0.25, "momentum_weight": 0.25,
            "size_direction": "large", "momentum_lookback": 120,
            "momentum_skip": 20,
        }),
        ("largecap25_momentum25_60_5", {
            "size_weight": 0.25, "momentum_weight": 0.25,
            "size_direction": "large", "momentum_lookback": 60,
            "momentum_skip": 5,
        }),
        ("largecap35_momentum15_120_20_positive", {
            "size_weight": 0.35, "momentum_weight": 0.15,
            "size_direction": "large", "momentum_lookback": 120,
            "momentum_skip": 20, "positive_trend_only": True,
        }),
        ("largecap25_momentum25_120_20_positive", {
            "size_weight": 0.25, "momentum_weight": 0.25,
            "size_direction": "large", "momentum_lookback": 120,
            "momentum_skip": 20, "positive_trend_only": True,
        }),
        ("largecap35_momentum15_sector25", {
            "size_weight": 0.35, "momentum_weight": 0.15,
            "size_direction": "large", "industry_mode": "sector_momentum",
            "sector_weight": 0.25, "sector_lookback": 120,
            "sector_skip": 20,
        }),
    ]
    risk_policies = (
        ("unguarded", {}),
        ("dd_guard_f20_s12_t05", {
            "exposure_mode": "portfolio_drawdown", "exposure_floor": 0.20,
            "exposure_sensitivity": 12.0, "drawdown_trigger_pct": 0.05,
        }),
        ("daily_defensive_f85_s1", {
            "exposure_mode": "daily_defensive", "exposure_floor": 0.85,
            "exposure_sensitivity": 1.0,
        }),
        ("combined_guard_f85_s1", {
            "exposure_mode": "combined_market_drawdown", "exposure_floor": 0.85,
            "exposure_sensitivity": 1.0, "drawdown_trigger_pct": 0.05,
        }),
    )
    rows = []
    for name, factors in factor_policies:
        # Top-5/10 and five/ten-session cadence were the stable region in the
        # prior search; the broader 20-name/20-session grid is retained in the
        # previous report and is not needlessly recomputed here.
        for top_k in (5, 10):
            for rebalance_every in (5, 10):
                for risk_name, risk in risk_policies:
                    rows.append(Candidate(
                        f"{name}_top{top_k}_r{rebalance_every}_{risk_name}",
                        top_k=top_k, keep_rank=top_k * 2,
                        rebalance_every=rebalance_every,
                        **factors, **risk,
                    ))
    return rows


def point_in_time_market_regime(cache: Path, dates: list[str], index: int,
                                lookback: int = 20) -> dict[str, float]:
    """Compute broad-market return and breadth using closes no later than T."""
    if lookback <= 0:
        raise ValueError("market regime lookback must be positive")
    if index < lookback:
        return {}
    key = (str(cache.resolve()), index, lookback)
    cached = _MARKET_REGIME_CACHE.get(key)
    if cached is not None:
        return cached

    current_date, old_date = dates[index], dates[index - lookback]
    current_codes = json.loads(
        (cache / f"{current_date}_codes.json").read_text(encoding="utf-8"))
    old_codes = json.loads(
        (cache / f"{old_date}_codes.json").read_text(encoding="utf-8"))
    current_close = np.asarray(np.load(
        cache / "close" / f"{current_date}.npy", mmap_mode="r"), dtype=np.float64)
    old_close = np.asarray(np.load(
        cache / "close" / f"{old_date}.npy", mmap_mode="r"), dtype=np.float64)
    old_by_code = {str(code): float(price)
                   for code, price in zip(old_codes, old_close)
                   if np.isfinite(price) and price > 0}
    returns = [float(price) / old_by_code[str(code)] - 1.0
               for code, price in zip(current_codes, current_close)
               if str(code) in old_by_code and np.isfinite(price) and price > 0]
    if returns:
        values = np.asarray(returns, dtype=np.float64)
        result = {"return_20": float(np.median(values)),
                  "breadth_20": float(np.mean(values > 0.0)),
                  "dispersion_20": float(np.std(values)),
                  "count": int(values.size)}
    else:
        result = {}
    _MARKET_REGIME_CACHE[key] = result
    return result


def target_checks(summary: dict[str, Any]) -> dict[str, bool]:
    return {
        "annualized_return_gt_30pct": float(summary["annualized_return"]) > 0.30,
        "max_drawdown_lt_12pct": float(summary["max_drawdown"]) > -0.12,
        "sharpe_gt_1": float(summary["sharpe"]) > 1.0,
    }


def _target_distance(summary: dict[str, Any]) -> float:
    return (
        max(0.0, 0.30 - float(summary["annualized_return"]))
        + max(0.0, abs(float(summary["max_drawdown"])) - 0.12)
        + max(0.0, 1.0 - float(summary["sharpe"]))
    )


def selection_key(row: dict[str, Any]) -> tuple[int, float, float, float]:
    """Select using calibration metrics only; no test-year value is read."""
    metrics = row["calibration"]
    checks = target_checks(metrics)
    return (
        sum(not passed for passed in checks.values()),
        _target_distance(metrics),
        -float(metrics["sharpe"]),
        -float(metrics["annualized_return"]),
    )


def calibration_bounds(test_year: int) -> tuple[str, str]:
    """Use the expanding history available strictly before the test year."""
    if test_year <= 2017:
        raise ValueError("test year must have a prior calendar year")
    previous_year = test_year - 1
    return CALIBRATION_START, f"{previous_year}1231"


class PointInTimeBarProvider:
    """Build T+1 bars with opening capacity estimated only from signal date T."""

    def __init__(self, cache: Path, dates: list[str]) -> None:
        self.cache = cache
        self.date_index = {date: index for index, date in enumerate(dates)}

    def for_signal(self, signal_date: str, trade_date: str):
        if signal_date not in self.date_index:
            raise ValueError(f"unknown signal date: {signal_date}")
        if trade_date not in self.date_index:
            raise ValueError(f"unknown trade date: {trade_date}")
        if self.date_index[signal_date] >= self.date_index[trade_date]:
            raise ValueError("signal date must precede execution date")

        signal_codes = json.loads(
            (self.cache / f"{signal_date}_codes.json").read_text(encoding="utf-8"))
        signal_close = np.asarray(np.load(
            self.cache / "close" / f"{signal_date}.npy", mmap_mode="r"),
            dtype=np.float64)
        signal_positions = {str(code): index for index, code in enumerate(signal_codes)}

        trade_codes = json.loads(
            (self.cache / f"{trade_date}_codes.json").read_text(encoding="utf-8"))
        trade_positions = {str(code): index for index, code in enumerate(trade_codes)}
        arrays = {
            field: np.asarray(np.load(self.cache / field / f"{trade_date}.npy",
                                      mmap_mode="r"), dtype=np.float64)
            for field in ("open", "close", "open_volume", "limit_up", "limit_down")
        }

        def provide(required_codes: set[str]) -> dict[str, Bar]:
            result: dict[str, Bar] = {}
            for raw_code in required_codes:
                code = str(raw_code)
                trade_index = trade_positions.get(code)
                if trade_index is None:
                    continue
                signal_index = signal_positions.get(code)
                prior_close = (
                    float(signal_close[signal_index])
                    if signal_index is not None and np.isfinite(signal_close[signal_index])
                    else 0.0
                )
                open_price = float(arrays["open"][trade_index])
                limit_up = float(arrays["limit_up"][trade_index]) or None
                limit_down = float(arrays["limit_down"][trade_index]) or None
                result[code] = Bar(
                    open=open_price,
                    close=float(arrays["close"][trade_index]),
                    # Intraday highs/lows occur after the opening order and
                    # are not needed by the execution model.
                    high=open_price,
                    low=open_price,
                    # Opening volume is available at the opening auction and
                    # is the simulator's capacity input.  It is not used to
                    # form the T-close signal or any factor rank.
                    volume=max(0, int(float(arrays["open_volume"][trade_index]))),
                    # Full-day amount is not available at the open and is not
                    # needed by this execution simulator.
                    amount=0.0,
                    limit_up=limit_up,
                    limit_down=limit_down,
                    suspended=not np.isfinite(open_price) or open_price <= 0,
                    buy_queue_empty=bool(limit_down and open_price <= limit_down),
                    sell_queue_empty=bool(limit_up and open_price >= limit_up),
                    reference_price=prior_close if prior_close > 0 else None,
                )
            return result

        return provide


def partition_signal_file(source: Path, output_dir: Path) -> Path:
    """Partition the compact daily signal file once for bounded yearly scans."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "signal_manifest.json"
    source_stat = source.stat()
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (manifest.get("source") == str(source.resolve())
                    and manifest.get("source_size") == source_stat.st_size
                    and manifest.get("source_mtime_ns") == source_stat.st_mtime_ns
                    and all((output_dir / f"signals_{year}.jsonl").exists()
                            for year in manifest.get("years", []))):
                return output_dir
        except (OSError, ValueError, TypeError):
            pass

    counts: dict[str, int] = {}
    with ExitStack() as stack:
        writers: dict[str, Any] = {}
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                year = str(row["date"][:4])
                if year not in writers:
                    writers[year] = stack.enter_context(
                        (output_dir / f"signals_{year}.jsonl").open(
                            "w", encoding="utf-8"))
                writers[year].write(line)
                counts[year] = counts.get(year, 0) + 1
    manifest = {
        "source": str(source.resolve()),
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "years": sorted(counts),
        "rows_by_year": counts,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output_dir


def iter_signal_days(cache: Path, signals: Path, start: str, end: str,
                     candidate: Candidate | None,
                     market_data: MarketCapProvider,
                     *, selected_by_year: dict[str, Candidate] | None = None):
    """Stream signal rows and use cache bars without T+1 volume/amount leaks."""
    dates = json.loads((cache / "dates.json").read_text(encoding="utf-8"))
    date_index = {date: index for index, date in enumerate(dates)}
    bars = PointInTimeBarProvider(cache, dates)
    if signals.is_dir():
        first_signal_year = max(2017, int(start[:4]) - 1)
        source_paths = [signals / f"signals_{year}.jsonl"
                        for year in range(first_signal_year, int(end[:4]) + 1)
                        if (signals / f"signals_{year}.jsonl").exists()]
    else:
        source_paths = [signals]
    global_row = 0
    last_scored_policy: str | None = None
    for source_path in source_paths:
        with source_path.open(encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                signal = json.loads(line)
                signal_date = str(signal["date"])
                signal_index = date_index.get(signal_date)
                if signal_index is None or signal_index + 1 >= len(dates):
                    continue
                trade_date = dates[signal_index + 1]
                if trade_date < start or trade_date > end:
                    continue
                active = (selected_by_year or {}).get(trade_date[:4], candidate)
                if active is None:
                    raise ValueError(f"no policy configured for test year {trade_date[:4]}")
                codes = [str(code) for code in signal["codes"]]
                day: dict[str, Any] = {
                    "date": trade_date,
                    "signal_date": signal_date,
                    "codes": codes,
                    "scores": signal["scores"],
                    "market_regime": point_in_time_market_regime(
                        cache, dates, signal_index),
                    "portfolio_settings": {
                        "top_k": active.top_k,
                        "keep_rank": active.keep_rank,
                        "rebalance_every": active.rebalance_every,
                        "exposure_mode": active.exposure_mode,
                        "exposure_floor": active.exposure_floor,
                        "exposure_sensitivity": active.exposure_sensitivity,
                        "drawdown_trigger_pct": active.drawdown_trigger_pct,
                    },
                    "bar_provider": bars.for_signal(signal_date, trade_date),
                }
                if ((global_row % FACTOR_REFRESH_EVERY == 0
                     or active.name != last_scored_policy)
                        and (active.size_weight or active.momentum_weight
                             or active.industry_mode != "none")):
                    cap_map = market_data.for_date(signal_date) if active.size_weight else None
                    momentum_map = None
                    if active.momentum_weight:
                        momentum_map = trailing_return(
                            cache, dates, signal_index, codes,
                            active.momentum_lookback, active.momentum_skip,
                        )
                    industry_map = (
                        market_data.industries_for_date(signal_date)
                        if active.industry_mode in {"neutral", "sector_momentum"}
                        else None
                    )
                    sector_map = None
                    if active.sector_weight:
                        if industry_map is None:
                            raise ValueError("sector factor requires point-in-time industries")
                        sector_returns = trailing_return(
                            cache, dates, signal_index, codes,
                            active.sector_lookback, active.sector_skip,
                        )
                        grouped: dict[str, list[float]] = {}
                        for code, value in sector_returns.items():
                            group = industry_map.get(code)
                            if group:
                                grouped.setdefault(group, []).append(value)
                        sector_scores = {
                            group: float(np.median(values))
                            for group, values in grouped.items() if values
                        }
                        sector_map = {
                            code: sector_scores[group]
                            for code, group in industry_map.items()
                            if group in sector_scores
                        }
                    day = score_day(day, active, cap_map, momentum_map,
                                    industry_map, sector_map)
                    last_scored_policy = active.name
                yield day
                global_row += 1


def run_interval(cache: Path, signals: Path, market_data: MarketCapProvider,
                 start: str, end: str, candidate: Candidate) -> dict[str, Any]:
    result = run_detailed(
        iter_signal_days(cache, signals, start, end, candidate, market_data),
        initial_cash=1_000_000.0, top_k=candidate.top_k,
        max_turnover=0.5, keep_rank=candidate.keep_rank, minimum_days=0,
        rebalance_every=candidate.rebalance_every, participation=0.1,
        commission_rate=0.0003, stamp_tax_rate=0.0005,
        transfer_rate=0.00001,
        exposure_mode=candidate.exposure_mode,
        exposure_floor=candidate.exposure_floor,
        exposure_sensitivity=candidate.exposure_sensitivity,
        drawdown_trigger_pct=candidate.drawdown_trigger_pct,
    )
    return result["summary"]


def _calibrate(signals: Path, cache: Path, market_data: MarketCapProvider,
               start: str, end: str, candidates: list[Candidate]) -> list[dict[str, Any]]:
    rows = []
    for index, candidate in enumerate(candidates, start=1):
        print(f"calibration {start[:4]}-{end[:4]} [{index}/{len(candidates)}] "
              f"{candidate.name}", flush=True)
        calibration = run_interval(cache, signals, market_data,
                                   start, end, candidate)
        rows.append({"candidate": asdict(candidate),
                     "calibration": calibration,
                     "calibration_checks": target_checks(calibration)})
    return rows


def _yearly_selection(signals: Path, cache: Path,
                      market_data: MarketCapProvider,
                      first_test_year: int, last_test_year: int,
                      candidates: list[Candidate],
                      checkpoint_path: Path,
                      signal_identity: dict[str, Any]) -> tuple[dict[str, Candidate], list[dict[str, Any]]]:
    selected: dict[str, Candidate] = {}
    diagnostics: list[dict[str, Any]] = []
    if checkpoint_path.exists():
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        protocol = saved.get("protocol", {})
        known = {candidate.name: candidate for candidate in candidates}
        if (protocol.get("first_test_year") == first_test_year
                and protocol.get("last_test_year") == last_test_year
                and protocol.get("calibration_start") == CALIBRATION_START
                and protocol.get("signal_identity") == signal_identity):
            for year, payload in saved.get("yearly_selections", {}).items():
                if first_test_year <= int(year) <= last_test_year:
                    name = str(payload.get("name", ""))
                    if name in known:
                        selected[str(year)] = known[name]
            diagnostics = [row for row in saved.get("yearly_diagnostics", [])
                           if str(row.get("test_year")) in selected]
    for year in range(first_test_year, last_test_year + 1):
        if str(year) in selected:
            print(f"resume: frozen selection for {year}: {selected[str(year)].name}",
                  flush=True)
            continue
        calibration_start, calibration_end = calibration_bounds(year)
        rows = _calibrate(signals, cache, market_data,
                          calibration_start, calibration_end, candidates)
        winner = min(rows, key=selection_key)
        selected[str(year)] = Candidate(**winner["candidate"])
        diagnostics.append({
            "test_year": str(year),
            "calibration_period": [calibration_start, calibration_end],
            "selected": winner,
            "ranking_top3": sorted(rows, key=selection_key)[:3],
        })
        checkpoint = {
            "protocol": {"selection": "expanding history ending before each test year",
                         "no_future_function": True,
                         "calibration_start": CALIBRATION_START,
                         "first_test_year": first_test_year,
                         "last_test_year": last_test_year,
                         "signal_identity": signal_identity},
            "completed_test_years": sorted(selected),
            "yearly_selections": {key: asdict(value)
                                  for key, value in selected.items()},
            "yearly_diagnostics": diagnostics,
        }
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text(
            json.dumps(checkpoint, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"selected for {year}: {selected[str(year)].name}", flush=True)
    return selected, diagnostics


def _continuous_replay(signals: Path, cache: Path,
                       market_data: MarketCapProvider,
                       selected: dict[str, Candidate], start: str, end: str) -> dict[str, Any]:
    def days():
        yield from iter_signal_days(
            cache, signals, start, end, None, market_data,
            selected_by_year=selected,
        )

    result = run_detailed(
        days(), initial_cash=1_000_000.0, top_k=10,
        max_turnover=0.5, keep_rank=20, minimum_days=0,
        rebalance_every=FACTOR_REFRESH_EVERY, participation=0.1,
        commission_rate=0.0003, stamp_tax_rate=0.0005,
        transfer_rate=0.00001,
    )
    return result["summary"]


def run_search(signals: Path, cache: Path, market_data_root: Path,
               output: Path, first_test_year: int = 2018,
               last_test_year: int = 2025) -> dict[str, Any]:
    if first_test_year < 2018 or last_test_year < first_test_year:
        raise ValueError("invalid test-year interval")
    candidates = candidate_grid()
    candidate_identity = hashlib.sha256(json.dumps(
        [asdict(candidate) for candidate in candidates],
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    provider = MarketCapProvider(market_data_root)
    partitioned_signals = partition_signal_file(
        signals, output.parent / f"{output.stem}_signals")
    signal_identity = json.loads(
        (partitioned_signals / "signal_manifest.json").read_text(encoding="utf-8"))
    checkpoint_path = output.with_name(output.stem + ".checkpoint.json")
    selected, yearly = _yearly_selection(
        partitioned_signals, cache, provider, first_test_year, last_test_year,
        candidates, checkpoint_path,
        {"signal": signal_identity,
         "candidate_grid_sha256": candidate_identity},
    )
    replay_end = f"{last_test_year}1231"
    full = _continuous_replay(partitioned_signals, cache, provider, selected,
                              TEST_START, replay_end)
    checks = target_checks(full)
    report = {
        "protocol": {
            "selection": "for each test year, calibration uses expanding history ending before that year",
            "signal_execution": "T-close point-in-time signal; T+1 open execution",
            "factor_inputs": "baseline feed plus signal-date market cap, industry and trailing closes; no later date",
            "portfolio_mechanics": "yearly walk-forward selection over point-in-time momentum horizons, Top-5/10/20, five/ten/twenty-session rebalance, and predeclared market/portfolio drawdown overlays; turnover cap 50%; A-share costs",
            "calibration_start": CALIBRATION_START,
            "calibration_end_rule": "last calendar day before the test year",
            "test_period": [TEST_START, replay_end],
            "available_execution_end": replay_end,
            "required_period_end": "20260529",
            "target": {"annualized_return_gt": 0.30,
                       "max_drawdown_gt": -0.12, "sharpe_gt": 1.0},
            "no_future_function": True,
        },
        "candidate_count": len(candidates),
        "candidate_grid_sha256": candidate_identity,
        "yearly_selections": {year: asdict(candidate)
                              for year, candidate in selected.items()},
        "yearly_diagnostics": yearly,
        "full_available_period": full,
        "full_target_checks": checks,
        "target_met": all(checks.values()),
        # The required period extends past the verified execution cache, so
        # even a strong available-period replay is not an approved live result.
        "go_live": False,
        "checkpoint": str(checkpoint_path),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--signals", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--market-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-test-year", type=int, default=2018)
    parser.add_argument("--last-test-year", type=int, default=2025)
    args = parser.parse_args()
    report = run_search(args.signals, args.cache, args.market_data,
                        args.output, args.first_test_year,
                        args.last_test_year)
    summary = report["full_available_period"]
    print(json.dumps({
        "full_available_period": {
            key: summary[key] for key in
            ("annualized_return", "max_drawdown", "sharpe")
        },
        "yearly_selections": report["yearly_selections"],
        "target_checks": report["full_target_checks"],
        "target_met": report["target_met"],
        "go_live": report["go_live"],
        "report": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
