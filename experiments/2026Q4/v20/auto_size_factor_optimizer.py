"""Search a point-in-time size overlay on the existing low-vol/liquid signal."""
from __future__ import annotations

import argparse
import json
import math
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
DEFAULT_MARKET_DATA = Path(r"D:\tool\dataset\source_data\quant_data")


@dataclass(frozen=True)
class Candidate:
    name: str
    size_weight: float = 0.0
    momentum_weight: float = 0.0
    size_direction: str = "small"
    momentum_lookback: int = 120
    momentum_skip: int = 20
    top_k: int = 20
    keep_rank: int = 40
    rebalance_every: int = 10
    exposure_mode: str = "none"
    exposure_floor: float = 0.35
    exposure_sensitivity: float = 4.0
    drawdown_trigger_pct: float = 0.0
    allocation_mode: str = "equal"
    volatility_lookback: int = 20
    inverse_vol_blend: float = 1.0
    industry_mode: str = "none"
    sector_weight: float = 0.0
    sector_lookback: int = 60
    sector_skip: int = 5
    positive_trend_only: bool = False

    @property
    def base_weight(self) -> float:
        return 1.0 - self.size_weight - self.momentum_weight - self.sector_weight


def candidate_grid() -> list[Candidate]:
    """Fixed grid; calibration selects, later years are only reported."""
    rows = [Candidate("baseline_lowvol_liquid")]
    for weight in (0.10, 0.25, 0.40, 0.60, 0.80, 1.0):
        rows.append(Candidate(f"smallcap_{weight:.2f}", size_weight=weight))
    for weight in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
                   0.50, 0.60, 0.70):
        rows.append(Candidate(f"largecap_{weight:.2f}", size_weight=weight,
                              size_direction="large"))
    rows.extend((
        Candidate("largecap_0.20_top5", size_weight=0.20,
                  size_direction="large", top_k=5, keep_rank=10),
        Candidate("largecap_0.25_top5", size_weight=0.25,
                  size_direction="large", top_k=5, keep_rank=10),
        Candidate("largecap_0.20_top10", size_weight=0.20,
                  size_direction="large", top_k=10, keep_rank=20),
        Candidate("largecap_0.25_top10", size_weight=0.25,
                  size_direction="large", top_k=10, keep_rank=20),
        Candidate("largecap_0.25_top30", size_weight=0.25,
                  size_direction="large", top_k=30, keep_rank=60),
        Candidate("largecap_0.25_rebalance5", size_weight=0.25,
                  size_direction="large", rebalance_every=5),
        Candidate("largecap_0.25_rebalance20", size_weight=0.25,
                  size_direction="large", rebalance_every=20),
        Candidate("largecap20_momentum20", size_weight=0.20,
                  momentum_weight=0.20, size_direction="large"),
        Candidate("largecap25_momentum25", size_weight=0.25,
                  momentum_weight=0.25, size_direction="large"),
        Candidate("largecap35_momentum15", size_weight=0.35,
                  momentum_weight=0.15, size_direction="large"),
        Candidate("smallcap20_momentum20", size_weight=0.20, momentum_weight=0.20),
        Candidate("smallcap40_momentum20", size_weight=0.40, momentum_weight=0.20),
        Candidate("smallcap20_momentum40", size_weight=0.20, momentum_weight=0.40),
        Candidate("smallcap20_momentum20_top10", size_weight=0.20,
                  momentum_weight=0.20, top_k=10, keep_rank=20),
        Candidate("smallcap20_momentum20_rebalance5", size_weight=0.20,
                  momentum_weight=0.20, rebalance_every=5),
    ))
    for floor in (0.05, 0.15, 0.25, 0.35, 0.50, 0.70, 0.85):
        for sensitivity in (1.0, 3.0, 6.0):
            rows.append(Candidate(
                f"largecap35_momentum15_dailydef_f{floor:.2f}_s{sensitivity:.0f}",
                size_weight=0.35, momentum_weight=0.15,
                size_direction="large", exposure_mode="daily_defensive",
                exposure_floor=floor, exposure_sensitivity=sensitivity,
            ))
    return rows


class MarketCapProvider:
    """Read only date-stamped market capitalization from the signal date."""

    def __init__(self, root: Path, field: str = "circ_mv") -> None:
        if field not in {"circ_mv", "total_mv"}:
            raise ValueError("market-cap field must be circ_mv or total_mv")
        self.root = root
        self.field = field
        self._cache: dict[str, dict[str, float]] = {}
        self._industry_cache: dict[str, dict[str, str]] = {}

    def _load_date(self, date: str) -> None:
        if date in self._cache and date in self._industry_cache:
            return
        path = self.root / date[:4] / f"hs_quant_base_{date}.json"
        if not path.exists():
            flat = self.root / f"hs_quant_base_{date}.json"
            if flat.exists():
                path = flat
            else:
                raise FileNotFoundError(f"no point-in-time market data for {date}: {path}")
        values: dict[str, float] = {}
        industries: dict[str, str] = {}
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                for code, stock in record.items():
                    info = stock.get("i", {}) if isinstance(stock, dict) else {}
                    raw = info.get(self.field)
                    try:
                        value = float(raw)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(value) and value > 0:
                        values[str(code)] = value
                    groups = info.get("xt_bk", [])
                    if isinstance(groups, list):
                        # SW1 is the broad Shenwan level. Exclude the index-
                        # weighted duplicate labels and keep only the label
                        # visible in the same point-in-time raw record.
                        broad = next((str(group) for group in groups
                                      if str(group).startswith("SW1")
                                      and "加权" not in str(group)), None)
                        if broad:
                            industries[str(code)] = broad
        if not values:
            raise ValueError(f"no valid {self.field} values found for {date} in {path}")
        self._cache[date] = values
        self._industry_cache[date] = industries

    def for_date(self, date: str) -> dict[str, float]:
        self._load_date(date)
        return self._cache[date]

    def industries_for_date(self, date: str) -> dict[str, str]:
        self._load_date(date)
        return self._industry_cache[date]


def _price_map(cache: Path, date: str) -> dict[str, float]:
    codes = json.loads((cache / f"{date}_codes.json").read_text(encoding="utf-8"))
    close = np.asarray(np.load(cache / "close" / f"{date}.npy", mmap_mode="r"),
                       dtype=np.float64)
    return {str(code): float(price) for code, price in zip(codes, close)
            if np.isfinite(price) and price > 0}


class PointInTimeVolatilityProvider:
    """Rolling realized volatility using only closes through the requested T."""

    def __init__(self, cache: Path, dates: list[str], lookback: int) -> None:
        if lookback <= 1:
            raise ValueError("volatility lookback must exceed one")
        self.cache = cache
        self.dates = dates
        self.lookback = lookback
        self.last_index: int | None = None
        self.price_maps: dict[int, dict[str, float]] = {}

    def for_date(self, signal_date: str, codes: list[str]) -> dict[str, float]:
        try:
            index = self.dates.index(signal_date)
        except ValueError as exc:
            raise ValueError(f"unknown volatility signal date: {signal_date}") from exc
        if index < self.lookback:
            return {}
        first = index - self.lookback
        if self.last_index is None or index <= self.last_index:
            self.price_maps = {
                position: _price_map(self.cache, self.dates[position])
                for position in range(first, index + 1)
            }
        else:
            self.price_maps = {position: prices
                               for position, prices in self.price_maps.items()
                               if position >= first}
            for position in range(self.last_index + 1, index + 1):
                self.price_maps[position] = _price_map(
                    self.cache, self.dates[position]
                )
        self.last_index = index

        samples: dict[str, list[float]] = {}
        for position in range(first + 1, index + 1):
            previous = self.price_maps[position - 1]
            current = self.price_maps[position]
            for code in previous.keys() & current.keys():
                before, after = previous[code], current[code]
                if before > 0 and after > 0:
                    samples.setdefault(code, []).append(math.log(after / before))
        min_observations = max(2, int(math.ceil(self.lookback * 0.8)))
        volatility = {
            code: float(np.std(values))
            for code, values in samples.items()
            if len(values) >= min_observations and np.std(values) > 0
        }
        return {str(code): volatility[str(code)]
                for code in codes if str(code) in volatility}


def inverse_volatility_weights(volatility: dict[str, float], codes: list[str],
                               blend: float) -> dict[str, float]:
    """Blend equal weighting with capped inverse-volatility sizing."""
    if not 0.0 <= blend <= 1.0:
        raise ValueError("inverse_vol_blend must be in [0, 1]")
    valid = np.asarray([volatility.get(str(code), np.nan) for code in codes],
                       dtype=np.float64)
    valid_mask = np.isfinite(valid) & (valid > 0)
    if not np.any(valid_mask):
        return {str(code): 1.0 for code in codes}
    lower, upper = np.quantile(valid[valid_mask], [0.10, 0.90])
    clipped = np.clip(valid, lower, upper)
    inverse = 1.0 / clipped
    reference = float(np.median(inverse[valid_mask]))
    weights = np.ones(len(codes), dtype=np.float64)
    weights[valid_mask] = ((1.0 - blend)
                           + blend * np.clip(inverse[valid_mask] / reference,
                                             0.25, 4.0))
    return {str(code): float(weight) for code, weight in zip(codes, weights)}


def trailing_return(cache: Path, dates: list[str], index: int, codes: list[str],
                    lookback: int, skip_recent: int) -> dict[str, float]:
    """Compute return from historical closes only; the newest endpoint is T."""
    if lookback <= 0 or not 0 <= skip_recent < lookback:
        raise ValueError("invalid momentum lookback/skip")
    if index < lookback:
        return {}
    start = _price_map(cache, dates[index - lookback])
    end = _price_map(cache, dates[index - skip_recent])
    return {str(code): end[str(code)] / start[str(code)] - 1.0
            for code in codes
            if str(code) in start and str(code) in end}


def score_day(day: dict[str, Any], candidate: Candidate,
              market_caps: dict[str, float] | None = None,
              momentum: dict[str, float] | None = None,
              industries: dict[str, str] | None = None,
              sector_signal: dict[str, float] | None = None) -> dict[str, Any]:
    """Blend cross-sectional ranks, with no data dated after signal_date."""
    if not 0 <= candidate.size_weight <= 1 or not 0 <= candidate.momentum_weight <= 1:
        raise ValueError("factor weights must be in [0, 1]")
    if candidate.base_weight < 0:
        raise ValueError("factor weights must sum to at most one")
    if candidate.size_direction not in {"small", "large"}:
        raise ValueError("size direction must be small or large")
    if candidate.industry_mode not in {"none", "neutral", "sector_momentum"}:
        raise ValueError("industry_mode must be none, neutral or sector_momentum")
    if not 0 <= candidate.sector_weight <= 1:
        raise ValueError("sector_weight must be in [0, 1]")
    if candidate.sector_weight and candidate.industry_mode != "sector_momentum":
        raise ValueError("sector_weight requires industry_mode='sector_momentum'")
    codes = [str(code) for code in day["codes"]]
    base = np.asarray(day["scores"], dtype=np.float64)
    if base.shape != (len(codes),):
        raise ValueError("day codes and scores have different lengths")

    valid = np.isfinite(base)
    cap = None
    values = None
    if candidate.size_weight:
        if market_caps is None:
            raise ValueError("size factor requires signal-date market caps")
        cap = np.asarray([market_caps.get(code, np.nan) for code in codes], dtype=np.float64)
        valid &= np.isfinite(cap) & (cap > 0)

    if candidate.momentum_weight:
        if momentum is None:
            raise ValueError("momentum factor requires signal-date trailing returns")
        values = np.asarray([momentum.get(code, np.nan) for code in codes], dtype=np.float64)
        valid &= np.isfinite(values)
        if candidate.positive_trend_only:
            valid &= values > 0.0
    elif candidate.positive_trend_only:
        raise ValueError("positive_trend_only requires a momentum factor")

    if candidate.industry_mode in {"neutral", "sector_momentum"}:
        if industries is None:
            raise ValueError("industry mode requires signal-date industries")
        group_values = np.asarray([industries.get(code, "") for code in codes], dtype=object)
        valid &= np.asarray([bool(group) for group in group_values], dtype=bool)
    else:
        group_values = None

    sector_values = None
    if candidate.sector_weight:
        if sector_signal is None:
            raise ValueError("sector factor requires signal-date sector scores")
        sector_values = np.asarray(
            [sector_signal.get(code, np.nan) for code in codes], dtype=np.float64
        )
        valid &= np.isfinite(sector_values)

    def factor_rank(vector: np.ndarray) -> np.ndarray:
        ranks = percentile_rank(vector, valid)
        if candidate.industry_mode != "neutral" or group_values is None:
            return ranks
        neutral = np.full(len(vector), np.nan, dtype=np.float64)
        for group in np.unique(group_values[valid]):
            group_mask = valid & (group_values == group) & np.isfinite(ranks)
            if np.any(group_mask):
                neutral[group_mask] = percentile_rank(vector[group_mask],
                                                      np.ones(np.sum(group_mask), dtype=bool))
        return neutral

    def sector_rank(vector: np.ndarray) -> np.ndarray:
        if group_values is None:
            return percentile_rank(vector, valid)
        groups = [str(group) for group in np.unique(group_values[valid])]
        means = {
            group: float(np.nanmean(vector[valid & (group_values == group)]))
            for group in groups
        }
        ordered = sorted(groups, key=lambda group: means[group])
        ranks = np.full(len(vector), np.nan, dtype=np.float64)
        if ordered:
            group_rank = {group: rank for group, rank in zip(
                ordered, np.linspace(0.0, 1.0, len(ordered))
            )}
            for group, rank in group_rank.items():
                ranks[valid & (group_values == group)] = rank
        return ranks

    # All components use the same eligible cross-section. A missing factor or
    # invalid baseline score must not distort percentile cut points.
    combined = np.zeros(len(codes), dtype=np.float64)
    if candidate.base_weight:
        combined += candidate.base_weight * np.nan_to_num(
            factor_rank(base), nan=0.0)
    if candidate.size_weight:
        size_signal = -np.log(cap) if candidate.size_direction == "small" else np.log(cap)
        combined += candidate.size_weight * np.nan_to_num(
            factor_rank(size_signal), nan=0.0)
    if candidate.momentum_weight:
        combined += candidate.momentum_weight * np.nan_to_num(
            factor_rank(values), nan=0.0)
    if candidate.sector_weight:
        assert sector_values is not None
        combined += candidate.sector_weight * np.nan_to_num(
            sector_rank(sector_values), nan=0.0)

    scores = np.full(len(codes), np.nan, dtype=np.float64)
    scores[valid] = combined[valid]
    return {**day, "scores": scores.tolist()}


def _summary(result: dict[str, Any]) -> dict[str, Any]:
    summary = result["summary"]
    keys = ("days", "final_value", "total_return", "annualized_return", "sharpe",
            "max_drawdown", "annualized_volatility", "sortino", "calmar",
            "average_exposure", "avg_turnover", "yearly_returns")
    return {key: summary[key] for key in keys}


def run_interval(execution_dir: Path, cache: Path, candidate: Candidate,
                 start: str, end: str, market_caps: MarketCapProvider,
                 trailing_stop_pct: float | None = None) -> dict[str, Any]:
    paths = execution_paths(execution_dir, int(start[:4]), int(end[:4]))
    dates = json.loads((cache / "dates.json").read_text(encoding="utf-8"))
    date_index = {date: index for index, date in enumerate(dates)}
    volatility_provider = (
        PointInTimeVolatilityProvider(cache, dates, candidate.volatility_lookback)
        if candidate.allocation_mode == "inverse_vol" else None
    )
    if candidate.allocation_mode not in {"equal", "inverse_vol"}:
        raise ValueError("allocation_mode must be equal or inverse_vol")

    def adjusted_days() -> Iterator[dict[str, Any]]:
        for row_number, day in enumerate(stream_days(paths, start_date=start,
                                                     end_date=end)):
            # Scores are consumed only on rebalance days. Avoid opening a large
            # intraday source file on days when the portfolio cannot trade.
            if row_number % candidate.rebalance_every:
                yield day
                continue
            signal_date = day.get("signal_date")
            if signal_date not in date_index:
                raise ValueError(f"execution day has no signal-date index: {signal_date}")
            cap_map = market_caps.for_date(signal_date) if candidate.size_weight else None
            momentum_map = None
            if candidate.momentum_weight:
                momentum_map = trailing_return(
                    cache, dates, date_index[signal_date], day["codes"],
                    candidate.momentum_lookback, candidate.momentum_skip)
            industry_map = (
                market_caps.industries_for_date(signal_date)
                if candidate.industry_mode in {"neutral", "sector_momentum"}
                else None
            )
            sector_map = None
            if candidate.sector_weight:
                if industry_map is None:
                    raise ValueError("sector factor requires signal-date industries")
                sector_returns = trailing_return(
                    cache, dates, date_index[signal_date], day["codes"],
                    candidate.sector_lookback, candidate.sector_skip,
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
            scored = score_day(day, candidate, cap_map, momentum_map,
                               industry_map, sector_map)
            if volatility_provider is not None:
                volatility = volatility_provider.for_date(signal_date, day["codes"])
                scored["allocation_weights"] = inverse_volatility_weights(
                    volatility, day["codes"], candidate.inverse_vol_blend,
                )
            yield scored

    result = run_detailed(
        adjusted_days(), initial_cash=1_000_000.0,
        top_k=candidate.top_k, max_turnover=0.5,
        keep_rank=candidate.keep_rank, minimum_days=0,
        rebalance_every=candidate.rebalance_every, participation=0.1,
        commission_rate=0.0003, stamp_tax_rate=0.0005,
        transfer_rate=0.00001,
        exposure_mode=candidate.exposure_mode,
        exposure_floor=candidate.exposure_floor,
        exposure_sensitivity=candidate.exposure_sensitivity,
        drawdown_trigger_pct=candidate.drawdown_trigger_pct,
        trailing_stop_pct=trailing_stop_pct,
    )
    return _summary(result)


def _calibration_key(row: dict[str, Any]) -> tuple[float, float, float]:
    summary = row["calibration"]
    return (float(summary["sharpe"]), float(summary["annualized_return"]),
            float(summary["max_drawdown"]))


def run_search(execution_dir: Path, cache: Path, market_data: Path,
               output: Path, market_cap_field: str = "circ_mv",
               candidate_prefix: str | None = None) -> dict[str, Any]:
    provider = MarketCapProvider(market_data, market_cap_field)
    rows = []
    candidates = [candidate for candidate in candidate_grid()
                  if candidate_prefix is None
                  or candidate.name.startswith(candidate_prefix)]
    if not candidates:
        raise ValueError(f"no candidates match prefix: {candidate_prefix}")
    for index, candidate in enumerate(candidates, start=1):
        print(f"[{index}/{len(candidates)}] calibration {candidate.name}", flush=True)
        calibration = run_interval(execution_dir, cache, candidate,
                                   CALIBRATION_START, CALIBRATION_END, provider)
        print(f"[{index}/{len(candidates)}] diagnostic OOS {candidate.name}", flush=True)
        oos = run_interval(execution_dir, cache, candidate,
                           OOS_START, OOS_END, provider)
        rows.append({"candidate": asdict(candidate), "calibration": calibration,
                     "out_of_sample": oos})
    selected = max(rows, key=_calibration_key)
    candidate = Candidate(**selected["candidate"])
    full = run_interval(execution_dir, cache, candidate,
                        CALIBRATION_START, OOS_END, provider)
    oos = selected["out_of_sample"]
    metrics_met = (oos["annualized_return"] > 0.30
                   and oos["max_drawdown"] > -0.12 and oos["sharpe"] > 1.0)
    result = {
        "protocol": {
            "signal_execution": "T close signal; T+1 open fill; existing A-share execution constraints and costs",
            "size_feature": f"{market_cap_field} from the raw point-in-time record dated exactly at signal_date T",
            "momentum_feature": "close(T-skip)/close(T-lookback)-1, both endpoints at or before T",
            "rebalance_scoring": "factor data read only on rebalance signals; no later record is loaded",
            "calibration_period": [CALIBRATION_START, CALIBRATION_END],
            "diagnostic_out_of_sample_period": [OOS_START, OOS_END],
            "full_available_period": [CALIBRATION_START, OOS_END],
            "market_cap_source": str(market_data),
            "market_cap_field": market_cap_field,
            "available_execution_end": "20251231",
            "required_user_period_end": "20260529",
            "target": {"annualized_return_gt": 0.30,
                       "max_drawdown_gt": -0.12, "sharpe_gt": 1.0},
            "selection": "highest calibration Sharpe, then annualized return, then shallower drawdown",
            "oos_caveat": "2021-2025 has appeared in earlier project experiments; these comparisons are diagnostic, not a fresh untouched holdout",
        },
        "candidate_count": len(rows),
        "selected": {"candidate": asdict(candidate),
                     "calibration": selected["calibration"],
                     "out_of_sample": oos,
                     "full_available_period": full},
        "best_oos_by_annualized_return": max(
            rows, key=lambda row: row["out_of_sample"]["annualized_return"]),
        "oos_target_metrics_met": metrics_met,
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
    parser.add_argument("--market-data", type=Path, default=DEFAULT_MARKET_DATA)
    parser.add_argument("--market-cap-field", choices=("circ_mv", "total_mv"),
                        default="circ_mv")
    parser.add_argument("--candidate-prefix",
                        help="optional fixed-grid prefix, e.g. largecap")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_search(args.execution_dir, args.cache, args.market_data,
                        args.output, args.market_cap_field,
                        args.candidate_prefix)
    selected = result["selected"]
    print(json.dumps({
        "selected": selected["candidate"],
        "calibration": {key: selected["calibration"][key]
                        for key in ("annualized_return", "sharpe", "max_drawdown")},
        "diagnostic_oos": {key: selected["out_of_sample"][key]
                           for key in ("annualized_return", "sharpe", "max_drawdown")},
        "full_available": {key: selected["full_available_period"][key]
                           for key in ("annualized_return", "sharpe", "max_drawdown")},
        "target_met": result["target_met"], "go_live": result["go_live"],
        "report": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
