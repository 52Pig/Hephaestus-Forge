# -*- coding: utf-8 -*-
"""Deterministic daily features derived from the stored front-adjusted bars."""

import calendar
import math
from datetime import datetime
from typing import Any, Dict, Optional, Sequence


SCHEMA_VERSION = 7


INTRADAY_FIELDS = {
    "intraday_features_available": False,
    "first_5m_return_pct": 0.0,
    "first_15m_return_pct": 0.0,
    "first_30m_return_pct": 0.0,
    "first_60m_return_pct": 0.0,
    "last_5m_return_pct": 0.0,
    "last_15m_return_pct": 0.0,
    "last_30m_return_pct": 0.0,
    "last_60m_return_pct": 0.0,
    "morning_return_pct": 0.0,
    "afternoon_return_pct": 0.0,
    "lunch_gap_pct": 0.0,
    "intraday_realized_volatility_pct": 0.0,
    "intraday_upside_volatility_pct": 0.0,
    "intraday_downside_volatility_pct": 0.0,
    "intraday_efficiency_ratio": 0.0,
    "intraday_max_drawdown_pct": 0.0,
    "intraday_max_runup_pct": 0.0,
    "intraday_high_time_minute": 0,
    "intraday_low_time_minute": 0,
    "morning_volume_share_pct": 0.0,
    "afternoon_volume_share_pct": 0.0,
    "morning_amount_share_pct": 0.0,
    "afternoon_amount_share_pct": 0.0,
    "up_volume_share_pct": 0.0,
    "down_volume_share_pct": 0.0,
    "signed_volume_imbalance_pct": 0.0,
    "top5_minute_amount_share_pct": 0.0,
}

ROLLING_EXTENDED_FIELDS = {
    "rolling_5d_available": False,
    "rolling_10d_available": False,
    "rolling_14d_available": False,
    "rolling_20d_available": False,
    "rolling_60d_available": False,
    "rolling_120d_available": False,
    "rolling_250d_available": False,
    "return_2d_available": False,
    "return_3d_available": False,
    "return_5d_available": False,
    "return_10d_available": False,
    "return_20d_available": False,
    "return_60d_available": False,
    "return_120d_available": False,
    "return_250d_available": False,
    "rsi_14_available": False,
    "stoch_14_available": False,
    "mfi_14_available": False,
    "dmi_14_available": False,
    "adx_14_available": False,
    "cci_20_available": False,
    "cmf_20_available": False,
    "bollinger_20_available": False,
    "donchian_20_available": False,
    "rolling_20_stats_available": False,
    "ma_120": 0.0,
    "ma_250": 0.0,
    "ema_12": 0.0,
    "ema_26": 0.0,
    "ema_50": 0.0,
    "ema_120": 0.0,
    "close_vs_ema12_pct": 0.0,
    "close_vs_ema26_pct": 0.0,
    "close_vs_ema50_pct": 0.0,
    "close_vs_ema120_pct": 0.0,
    "ema12_vs_ema26_pct": 0.0,
    "ma20_slope_5d_pct": 0.0,
    "ma60_slope_20d_pct": 0.0,
    "return_120d_pct": 0.0,
    "return_250d_pct": 0.0,
    "volatility_120d_pct": 0.0,
    "volatility_250d_pct": 0.0,
    "drawdown_120d_pct": 0.0,
    "drawdown_250d_pct": 0.0,
    "distance_to_120d_high_pct": 0.0,
    "distance_to_120d_low_pct": 0.0,
    "distance_to_250d_high_pct": 0.0,
    "distance_to_250d_low_pct": 0.0,
    "rolling_max_drawdown_20d_pct": 0.0,
    "rolling_max_drawdown_60d_pct": 0.0,
    "rolling_max_drawdown_120d_pct": 0.0,
    "rolling_max_drawdown_250d_pct": 0.0,
    "volume_vs_avg60": 0.0,
    "volume_vs_avg120": 0.0,
    "amount_vs_avg60": 0.0,
    "amount_vs_avg120": 0.0,
    "turnover_vs_avg5": 0.0,
    "turnover_vs_avg20": 0.0,
    "positive_day_ratio_20d_pct": 0.0,
    "negative_day_ratio_20d_pct": 0.0,
    "mean_positive_return_20d_pct": 0.0,
    "mean_negative_return_20d_pct": 0.0,
    "downside_volatility_20d_pct": 0.0,
    "return_skewness_20d": 0.0,
    "return_excess_kurtosis_20d": 0.0,
    "best_return_20d_pct": 0.0,
    "worst_return_20d_pct": 0.0,
    "donchian_upper_20": 0.0,
    "donchian_lower_20": 0.0,
    "donchian_position_20": 0.0,
    "bollinger_width_20_pct": 0.0,
    "stoch_k_14": 0.0,
    "stoch_d_14": 0.0,
    "stoch_j_14": 0.0,
    "williams_r_14": 0.0,
    "cci_20": 0.0,
    "mfi_14": 0.0,
    "cmf_20": 0.0,
    "plus_di_14": 0.0,
    "minus_di_14": 0.0,
    "adx_14": 0.0,
    "obv_imbalance_20d_pct": 0.0,
    "amount_to_circ_mv_pct": 0.0,
    "amihud_illiquidity_20d_per_1e8_cny": 0.0,
    "earnings_yield_ttm_pct": 0.0,
    "book_to_price_pct": 0.0,
    "sales_yield_ttm_pct": 0.0,
    "log_total_mv": 0.0,
    "log_circ_mv": 0.0,
    "log_daily_amount": 0.0,
    "log_daily_volume": 0.0,
    "has_circ_mv": False,
    "has_pe_ttm": False,
    "has_pb_mrq": False,
    "has_ps_ttm": False,
}

CROSS_SECTIONAL_FIELDS = {
    "cross_section_available": False,
    "market_return_rank_available": False,
    "market_turnover_rank_available": False,
    "market_amount_rank_available": False,
    "sector_return_rank_available": False,
    "market_universe_count": 0,
    "market_mean_return_pct": 0.0,
    "market_median_return_pct": 0.0,
    "market_advance_ratio_pct": 0.0,
    "market_decline_ratio_pct": 0.0,
    "market_return_rank_pct": 0.0,
    "market_turnover_rank_pct": 0.0,
    "market_amount_rank_pct": 0.0,
    "sector_universe_count": 0,
    "sector_mean_return_pct": 0.0,
    "sector_return_vs_market_pct": 0.0,
    "sector_return_rank_pct": 0.0,
}


DERIVED_FIELDS = {
    "trade_date": "",
    "exchange": "",
    "market": "",
    "feature_frequency": "daily",
    "feature_cutoff": "after_close",
    "front_adjusted": True,
    "adjustment_basis": "latest_front_adjusted",
    "adjustment_basis_uses_future_actions": True,
    "adjustment_weight": 0.0,
    "adjustment_offset": 0.0,
    "bar_open": 0.0,
    "bar_high": 0.0,
    "bar_low": 0.0,
    "bar_close": 0.0,
    "pre_close": 0.0,
    "daily_change": 0.0,
    "daily_pct_chg": 0.0,
    "gap_pct": 0.0,
    "amplitude_pct": 0.0,
    "intraday_return_pct": 0.0,
    "close_position_pct": 0.0,
    "daily_volume": 0.0,
    "daily_amount": 0.0,
    "vwap": 0.0,
    "vwap_deviation_pct": 0.0,
    "minute_count": 0,
    "expected_minute_count": 240,
    "missing_minute_count": 240,
    "minute_completeness_pct": 0.0,
    "first_timestamp": "",
    "last_timestamp": "",
    "up_minute_count": 0,
    "down_minute_count": 0,
    "flat_minute_count": 0,
    "zero_volume_minute_count": 0,
    "nonzero_trade_ratio_pct": 0.0,
    "has_trade": False,
    "is_suspended": True,
    "ohlc_valid": False,
    "industry_level1": "",
    "industry_level2": "",
    "industry_level3": "",
    "csrc_industry_level1": "",
    "csrc_industry_level2": "",
    "sector_count": 0,
    "history_days": 0,
    "return_2d_pct": 0.0,
    "return_3d_pct": 0.0,
    "return_5d_pct": 0.0,
    "return_10d_pct": 0.0,
    "return_20d_pct": 0.0,
    "return_60d_pct": 0.0,
    "ma_5": 0.0,
    "ma_10": 0.0,
    "ma_20": 0.0,
    "ma_60": 0.0,
    "close_vs_ma5_pct": 0.0,
    "close_vs_ma10_pct": 0.0,
    "close_vs_ma20_pct": 0.0,
    "close_vs_ma60_pct": 0.0,
    "close_vs_ma120_pct": 0.0,
    "close_vs_ma250_pct": 0.0,
    "volatility_5d_pct": 0.0,
    "volatility_20d_pct": 0.0,
    "volatility_60d_pct": 0.0,
    "drawdown_20d_pct": 0.0,
    "drawdown_60d_pct": 0.0,
    "distance_to_20d_high_pct": 0.0,
    "distance_to_20d_low_pct": 0.0,
    "distance_to_60d_high_pct": 0.0,
    "distance_to_60d_low_pct": 0.0,
    "atr_14": 0.0,
    "atr_14_pct": 0.0,
    "volume_vs_avg5": 0.0,
    "volume_vs_avg20": 0.0,
    "amount_vs_avg5": 0.0,
    "amount_vs_avg20": 0.0,
    "rsi_14": 0.0,
    "macd": 0.0,
    "macd_signal": 0.0,
    "macd_histogram": 0.0,
    "bollinger_upper_20": 0.0,
    "bollinger_middle_20": 0.0,
    "bollinger_lower_20": 0.0,
    "bollinger_position_20": 0.0,
    "up_streak_days": 0,
    "down_streak_days": 0,
    "trade_year": 0,
    "trade_month": 0,
    "trade_quarter": 0,
    "trade_day_of_month": 0,
    "trade_day_of_year": 0,
    "trade_weekday": 0,
    "is_calendar_month_end": False,
    "is_calendar_quarter_end": False,
    "is_calendar_year_end": False,
}
DERIVED_FIELDS.update(INTRADAY_FIELDS)
DERIVED_FIELDS.update(ROLLING_EXTENDED_FIELDS)
DERIVED_FIELDS.update(CROSS_SECTIONAL_FIELDS)


def _number(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _round(value: float) -> float:
    return round(value, 6) if math.isfinite(value) else 0.0


def classify_code(stock_code: str):
    suffix = stock_code.split(".")[-1].upper() if "." in stock_code else ""
    if suffix in {"SH", "SZ", "BJ"}:
        return {"SH": "SSE", "SZ": "SZSE", "BJ": "BSE"}[suffix], suffix
    return suffix, suffix


def industry_levels(sector_list: Sequence[Any]) -> Dict[str, str]:
    result = {
        "industry_level1": "",
        "industry_level2": "",
        "industry_level3": "",
        "csrc_industry_level1": "",
        "csrc_industry_level2": "",
    }
    for sector in sector_list:
        if not isinstance(sector, str):
            continue
        for prefix, key in (
            ("SW1", "industry_level1"),
            ("SW2", "industry_level2"),
            ("SW3", "industry_level3"),
            ("CSRC1", "csrc_industry_level1"),
            ("CSRC2", "csrc_industry_level2"),
        ):
            if sector.startswith(prefix) and not result[key]:
                result[key] = sector[len(prefix):]
    return result


def _intraday_features(rows: Sequence[Sequence[Any]]) -> Dict[str, Any]:
    result = dict(INTRADAY_FIELDS)
    if not rows:
        return result

    opens = [_number(row[1]) for row in rows]
    closes = [_number(row[2]) for row in rows]
    volumes = [_number(row[5]) for row in rows]
    amounts = [_number(row[6]) for row in rows]
    minute_returns = [_number(row[8]) for row in rows[1:]]
    morning_indices = []
    afternoon_indices = []
    clock_minutes = {}
    for index, row in enumerate(rows):
        timestamp = str(row[0])
        try:
            hhmm = int(timestamp[8:12])
            minute_of_day = (hhmm // 100) * 60 + hhmm % 100
        except (TypeError, ValueError):
            continue
        clock_minutes[index] = minute_of_day
        if minute_of_day <= 11 * 60 + 30:
            morning_indices.append(index)
        elif minute_of_day >= 13 * 60:
            afternoon_indices.append(index)

    result["intraday_features_available"] = True
    for duration in (5, 15, 30, 60):
        first_period = [
            index
            for index in morning_indices
            if clock_minutes[index] <= 9 * 60 + 30 + duration
        ]
        last_period = [
            index
            for index, minute in clock_minutes.items()
            if minute >= 15 * 60 - duration + 1
        ]
        if first_period and opens[first_period[0]] > 0:
            result["first_{}m_return_pct".format(duration)] = _round(
                (closes[first_period[-1]] / opens[first_period[0]] - 1.0) * 100.0
            )
        if last_period and opens[last_period[0]] > 0:
            result["last_{}m_return_pct".format(duration)] = _round(
                (closes[last_period[-1]] / opens[last_period[0]] - 1.0) * 100.0
            )

    if morning_indices:
        first_morning = morning_indices[0]
        last_morning = morning_indices[-1]
        if opens[first_morning] > 0:
            result["morning_return_pct"] = _round(
                (closes[last_morning] / opens[first_morning] - 1.0) * 100.0
            )
    if afternoon_indices:
        first_afternoon = afternoon_indices[0]
        last_afternoon = afternoon_indices[-1]
        if opens[first_afternoon] > 0:
            result["afternoon_return_pct"] = _round(
                (closes[last_afternoon] / opens[first_afternoon] - 1.0) * 100.0
            )
        if morning_indices and closes[morning_indices[-1]] > 0:
            result["lunch_gap_pct"] = _round(
                (opens[first_afternoon] / closes[morning_indices[-1]] - 1.0) * 100.0
            )

    squared_returns = [value * value for value in minute_returns]
    upside_returns = [max(value, 0.0) ** 2 for value in minute_returns]
    downside_returns = [min(value, 0.0) ** 2 for value in minute_returns]
    result["intraday_realized_volatility_pct"] = _round(math.sqrt(sum(squared_returns)))
    result["intraday_upside_volatility_pct"] = _round(math.sqrt(sum(upside_returns)))
    result["intraday_downside_volatility_pct"] = _round(math.sqrt(sum(downside_returns)))

    absolute_path = sum(abs(closes[index] - closes[index - 1]) for index in range(1, len(closes)))
    if absolute_path > 0:
        result["intraday_efficiency_ratio"] = _round(
            abs(closes[-1] - opens[0]) / absolute_path
        )

    running_high = closes[0]
    running_low = closes[0]
    max_drawdown = 0.0
    max_runup = 0.0
    for close in closes:
        if running_high > 0:
            max_drawdown = min(max_drawdown, (close / running_high - 1.0) * 100.0)
        if running_low > 0:
            max_runup = max(max_runup, (close / running_low - 1.0) * 100.0)
        running_high = max(running_high, close)
        running_low = min(running_low, close)
    result["intraday_max_drawdown_pct"] = _round(max_drawdown)
    result["intraday_max_runup_pct"] = _round(max_runup)
    high_index = max(clock_minutes, key=lambda index: _number(rows[index][3])) if clock_minutes else None
    low_index = min(clock_minutes, key=lambda index: _number(rows[index][4])) if clock_minutes else None
    if high_index is not None:
        result["intraday_high_time_minute"] = (
            clock_minutes[high_index] - 9 * 60 - 30
            if high_index in morning_indices
            else 120 + clock_minutes[high_index] - 13 * 60
        )
    if low_index is not None:
        result["intraday_low_time_minute"] = (
            clock_minutes[low_index] - 9 * 60 - 30
            if low_index in morning_indices
            else 120 + clock_minutes[low_index] - 13 * 60
        )

    total_volume = sum(volumes)
    total_amount = sum(amounts)
    morning_volume = sum(volumes[index] for index in morning_indices)
    afternoon_volume = sum(volumes[index] for index in afternoon_indices)
    morning_amount = sum(amounts[index] for index in morning_indices)
    afternoon_amount = sum(amounts[index] for index in afternoon_indices)
    if total_volume > 0:
        result["morning_volume_share_pct"] = _round(morning_volume / total_volume * 100.0)
        result["afternoon_volume_share_pct"] = _round(afternoon_volume / total_volume * 100.0)
        up_volume = sum(volumes[index] for index, value in enumerate(rows) if _number(value[8]) > 0)
        down_volume = sum(volumes[index] for index, value in enumerate(rows) if _number(value[8]) < 0)
        result["up_volume_share_pct"] = _round(up_volume / total_volume * 100.0)
        result["down_volume_share_pct"] = _round(down_volume / total_volume * 100.0)
        result["signed_volume_imbalance_pct"] = _round(
            (up_volume - down_volume) / total_volume * 100.0
        )
    if total_amount > 0:
        result["morning_amount_share_pct"] = _round(morning_amount / total_amount * 100.0)
        result["afternoon_amount_share_pct"] = _round(afternoon_amount / total_amount * 100.0)
        result["top5_minute_amount_share_pct"] = _round(
            sum(sorted(amounts, reverse=True)[:5]) / total_amount * 100.0
        )
    return result


def compute_daily_features(
    stock_code: str,
    trade_date: str,
    minute_data: Sequence[Sequence[Any]],
    adj_factor: float,
    latest_factor: float,
    previous_close: Optional[float] = None,
    sector_list: Optional[Sequence[Any]] = None,
    transform=None,
) -> Dict[str, Any]:
    exchange, market = classify_code(stock_code)
    rows = list(minute_data)
    weight, offset = transform if transform is not None else (
        _number(adj_factor) / _number(latest_factor) if _number(latest_factor) > 0 else 0.0, 0.0
    )
    features = dict(DERIVED_FIELDS)
    features.update(
        {
            "trade_date": trade_date,
            "exchange": exchange,
            "market": market,
            "front_adjusted": True,
            "adjustment_basis": "corporate_action_front_adjusted" if transform is not None else "latest_front_adjusted",
            "adjustment_weight": weight,
            "adjustment_offset": offset,
            "minute_count": len(rows),
            "missing_minute_count": max(0, 240 - len(rows)),
            "first_timestamp": str(rows[0][0]) if rows else "",
            "last_timestamp": str(rows[-1][0]) if rows else "",
        }
    )
    parsed_date = datetime.strptime(trade_date, "%Y%m%d").date()
    features.update(
        {
            "trade_year": parsed_date.year,
            "trade_month": parsed_date.month,
            "trade_quarter": (parsed_date.month - 1) // 3 + 1,
            "trade_day_of_month": parsed_date.day,
            "trade_day_of_year": parsed_date.timetuple().tm_yday,
            "trade_weekday": parsed_date.weekday(),
            "is_calendar_month_end": parsed_date.day == calendar.monthrange(parsed_date.year, parsed_date.month)[1],
            "is_calendar_quarter_end": parsed_date.month in (3, 6, 9, 12)
            and parsed_date.day == calendar.monthrange(parsed_date.year, parsed_date.month)[1],
            "is_calendar_year_end": parsed_date.month == 12 and parsed_date.day == 31,
        }
    )
    features["minute_completeness_pct"] = _round(min(len(rows), 240) / 240.0 * 100.0)
    features.update(industry_levels(sector_list or []))
    features["sector_count"] = len([item for item in (sector_list or []) if item])
    if not rows:
        return features

    opens = [_number(row[1]) for row in rows]
    closes = [_number(row[2]) for row in rows]
    highs = [_number(row[3]) for row in rows]
    lows = [_number(row[4]) for row in rows]
    volumes = [_number(row[5]) for row in rows]
    amounts = [_number(row[6]) for row in rows]
    daily_open = opens[0]
    daily_close = closes[-1]
    daily_high = max(highs)
    daily_low = min(lows)
    daily_volume = sum(volumes)
    daily_amount = sum(amounts)
    features.update(
        {
            "bar_open": _round(daily_open),
            "bar_high": _round(daily_high),
            "bar_low": _round(daily_low),
            "bar_close": _round(daily_close),
            "pre_close": _round(_number(previous_close)),
            "daily_volume": _round(daily_volume),
            "daily_amount": _round(daily_amount),
            "vwap": _round(
                (daily_amount / daily_volume) * weight + offset
                if daily_volume > 0
                else 0.0
            ),
            "has_trade": daily_volume > 0 or daily_amount > 0,
            "is_suspended": daily_volume <= 0 and daily_amount <= 0,
            "ohlc_valid": (
                daily_high >= max(daily_open, daily_close)
                and daily_low <= min(daily_open, daily_close)
            ),
            "up_minute_count": sum(1 for row in rows if _number(row[8]) > 0),
            "down_minute_count": sum(1 for row in rows if _number(row[8]) < 0),
            "flat_minute_count": sum(1 for row in rows if _number(row[8]) == 0),
            "zero_volume_minute_count": sum(1 for value in volumes if value <= 0),
        }
    )
    features["nonzero_trade_ratio_pct"] = _round(
        (len(rows) - features["zero_volume_minute_count"]) / len(rows) * 100.0
    )
    if previous_close:
        features["daily_change"] = _round(daily_close - previous_close)
        features["daily_pct_chg"] = _round((daily_close - previous_close) / abs(previous_close) * 100.0)
        features["gap_pct"] = _round((daily_open - previous_close) / abs(previous_close) * 100.0)
        features["amplitude_pct"] = _round((daily_high - daily_low) / abs(previous_close) * 100.0)
    if daily_open > 0:
        features["intraday_return_pct"] = _round((daily_close / daily_open - 1.0) * 100.0)
    if daily_high > daily_low:
        features["close_position_pct"] = _round(
            (daily_close - daily_low) / (daily_high - daily_low) * 100.0
        )
    if features["vwap"] > 0:
        features["vwap_deviation_pct"] = _round(
            (daily_close / features["vwap"] - 1.0) * 100.0
        )
    features.update(_intraday_features(rows))
    return features


def add_rolling_features(
    stock_code: str, features: Dict[str, Any], history_by_code: Dict[str, list]
) -> None:
    """Add causal rolling indicators and retain the latest 250 sessions per code."""
    previous = history_by_code.get(stock_code, [])
    current_close = _number(features["bar_close"])
    current_high = _number(features["bar_high"])
    current_low = _number(features["bar_low"])
    current_volume = _number(features["daily_volume"])
    current_amount = _number(features["daily_amount"])
    previous_close = _number(features["pre_close"])
    current_return = _number(features["daily_pct_chg"])
    current_turnover = _number(features.get("turnover_pct"))
    turnover_available = features.get("turnover_pct") is not None and (
        bool(features.get("daily_basic_available")) or features.get("turnover_source") == "tdx_circulating_shares"
    )
    current_high_value = _number(features["bar_high"])
    current_low_value = _number(features["bar_low"])
    current_typical_price = (current_high_value + current_low_value + current_close) / 3.0
    true_range = max(
        current_high - current_low,
        abs(current_high - previous_close) if previous_close > 0 else 0.0,
        abs(current_low - previous_close) if previous_close > 0 else 0.0,
    )
    combined = previous + [
        {
            "close": current_close,
            "high": current_high,
            "low": current_low,
            "volume": current_volume,
            "amount": current_amount,
            "return_pct": current_return,
            "true_range": true_range,
            "turnover_pct": current_turnover,
            "turnover_available": turnover_available,
            "typical_price": current_typical_price,
            "plus_dm": 0.0,
            "minus_dm": 0.0,
        }
    ]
    features["history_days"] = len(previous)
    features["rolling_5d_available"] = len(combined) >= 5
    features["rolling_10d_available"] = len(combined) >= 10
    features["rolling_14d_available"] = len(combined) >= 15
    features["rolling_20d_available"] = len(combined) >= 20
    features["rolling_60d_available"] = len(combined) >= 60
    features["rolling_120d_available"] = len(combined) >= 120
    features["rolling_250d_available"] = len(combined) >= 250

    if previous:
        previous_item = previous[-1]
        upward_move = current_high_value - previous_item["high"]
        downward_move = previous_item["low"] - current_low_value
        combined[-1]["plus_dm"] = upward_move if upward_move > downward_move and upward_move > 0 else 0.0
        combined[-1]["minus_dm"] = downward_move if downward_move > upward_move and downward_move > 0 else 0.0

    if _number(features.get("circ_mv")) > 0:
        features["has_circ_mv"] = True
        features["amount_to_circ_mv_pct"] = _round(
            current_amount / _number(features["circ_mv"]) * 100.0
        )
    pe_ttm = _number(features.get("pe_ttm"))
    pb_mrq = _number(features.get("pb_mrq"))
    ps_ttm = _number(features.get("ps_ttm"))
    if pe_ttm != 0:
        features["has_pe_ttm"] = True
        features["earnings_yield_ttm_pct"] = _round(100.0 / pe_ttm)
    if pb_mrq != 0:
        features["has_pb_mrq"] = True
        features["book_to_price_pct"] = _round(100.0 / pb_mrq)
    if ps_ttm != 0:
        features["has_ps_ttm"] = True
        features["sales_yield_ttm_pct"] = _round(100.0 / ps_ttm)
    for source_field, target_field in (
        ("total_mv", "log_total_mv"),
        ("circ_mv", "log_circ_mv"),
        ("daily_amount", "log_daily_amount"),
        ("daily_volume", "log_daily_volume"),
    ):
        source_value = _number(features.get(source_field))
        if source_value > 0:
            features[target_field] = _round(math.log1p(source_value))

    for days in (2, 3, 5, 10, 20, 60, 120, 250):
        features["return_{}d_available".format(days)] = len(previous) >= days
        if len(previous) >= days and previous[-days]["close"] > 0:
            features["return_{}d_pct".format(days)] = _round(
                (current_close / previous[-days]["close"] - 1.0) * 100.0
            )

    for days in (5, 10, 20, 60, 120, 250):
        if len(combined) < days:
            continue
        window = combined[-days:]
        mean_close = sum(item["close"] for item in window) / days
        features["ma_{}".format(days)] = _round(mean_close)
        if mean_close > 0:
            features["close_vs_ma{}_pct".format(days)] = _round(
                (current_close / mean_close - 1.0) * 100.0
            )
        mean_volume = sum(item["volume"] for item in window) / days
        mean_amount = sum(item["amount"] for item in window) / days
        if days in (5, 20, 60, 120):
            if mean_volume > 0:
                features["volume_vs_avg{}".format(days)] = _round(
                    current_volume / mean_volume
                )
            if mean_amount > 0:
                features["amount_vs_avg{}".format(days)] = _round(
                    current_amount / mean_amount
                )
        if days in (5, 20):
            available_turnover = [item["turnover_pct"] for item in window if item["turnover_available"]]
            mean_turnover = (
                sum(available_turnover) / len(available_turnover)
                if available_turnover
                else 0.0
            )
            if turnover_available and mean_turnover > 0:
                features["turnover_vs_avg{}".format(days)] = _round(
                    current_turnover / mean_turnover
                )

        if days in (5, 20, 60, 120, 250):
            returns = [item["return_pct"] for item in window]
            if len(returns) > 1:
                mean_return = sum(returns) / len(returns)
                variance = sum((value - mean_return) ** 2 for value in returns) / len(returns)
                features["volatility_{}d_pct".format(days)] = _round(
                    math.sqrt(variance)
                )

        if days in (20, 60, 120, 250):
            high = max(item["high"] for item in window)
            low = min(item["low"] for item in window)
            if high > 0:
                features["drawdown_{}d_pct".format(days)] = _round(
                    (current_close / high - 1.0) * 100.0
                )
                features["distance_to_{}d_high_pct".format(days)] = _round(
                    (current_close / high - 1.0) * 100.0
                )
            if low > 0:
                features["distance_to_{}d_low_pct".format(days)] = _round(
                    (current_close / low - 1.0) * 100.0
                )
            peak = window[0]["close"]
            max_drawdown = 0.0
            for item in window:
                if peak > 0:
                    max_drawdown = min(max_drawdown, (item["close"] / peak - 1.0) * 100.0)
                peak = max(peak, item["close"])
            features["rolling_max_drawdown_{}d_pct".format(days)] = _round(max_drawdown)

    if len(combined) >= 20:
        features["rolling_20_stats_available"] = True
        close_window = [item["close"] for item in combined[-20:]]
        average_close = sum(close_window) / len(close_window)
        if average_close > 0:
            features["bollinger_20_available"] = True
            variance = sum((value - average_close) ** 2 for value in close_window) / len(close_window)
            deviation = math.sqrt(variance)
            features["bollinger_middle_20"] = _round(average_close)
            features["bollinger_upper_20"] = _round(average_close + 2.0 * deviation)
            features["bollinger_lower_20"] = _round(average_close - 2.0 * deviation)
            features["bollinger_width_20_pct"] = _round(
                (4.0 * deviation / average_close) * 100.0
            )
            if deviation > 0:
                features["bollinger_position_20"] = _round(
                    (current_close - (average_close - 2.0 * deviation))
                    / (4.0 * deviation)
                )

        window = combined[-20:]
        upper = max(item["high"] for item in window)
        lower = min(item["low"] for item in window)
        features["donchian_upper_20"] = _round(upper)
        features["donchian_lower_20"] = _round(lower)
        if upper > lower:
            features["donchian_20_available"] = True
            features["donchian_position_20"] = _round(
                (current_close - lower) / (upper - lower)
            )
        typical_prices = [item["typical_price"] for item in window]
        typical_average = sum(typical_prices) / len(typical_prices)
        mean_deviation = sum(abs(value - typical_average) for value in typical_prices) / len(typical_prices)
        if mean_deviation > 0:
            features["cci_20_available"] = True
            features["cci_20"] = _round(
                (current_typical_price - typical_average) / (0.015 * mean_deviation)
            )

        returns = [item["return_pct"] for item in window]
        positive_returns = [value for value in returns if value > 0]
        negative_returns = [value for value in returns if value < 0]
        features["positive_day_ratio_20d_pct"] = _round(
            len(positive_returns) / len(returns) * 100.0
        )
        features["negative_day_ratio_20d_pct"] = _round(
            len(negative_returns) / len(returns) * 100.0
        )
        if positive_returns:
            features["mean_positive_return_20d_pct"] = _round(
                sum(positive_returns) / len(positive_returns)
            )
        if negative_returns:
            features["mean_negative_return_20d_pct"] = _round(
                sum(negative_returns) / len(negative_returns)
            )
        features["downside_volatility_20d_pct"] = _round(
            math.sqrt(sum(min(value, 0.0) ** 2 for value in returns) / len(returns))
        )
        features["best_return_20d_pct"] = _round(max(returns))
        features["worst_return_20d_pct"] = _round(min(returns))
        return_mean = sum(returns) / len(returns)
        return_variance = sum((value - return_mean) ** 2 for value in returns) / len(returns)
        if return_variance > 0:
            return_std = math.sqrt(return_variance)
            features["return_skewness_20d"] = _round(
                sum((value - return_mean) ** 3 for value in returns)
                / len(returns)
                / (return_std ** 3)
            )
            features["return_excess_kurtosis_20d"] = _round(
                sum((value - return_mean) ** 4 for value in returns)
                / len(returns)
                / (return_std ** 4)
                - 3.0
            )
        total_window_volume = sum(item["volume"] for item in window)
        if total_window_volume > 0:
            signed_volume = sum(
                item["volume"] * (1.0 if item["return_pct"] > 0 else (-1.0 if item["return_pct"] < 0 else 0.0))
                for item in window
            )
            features["obv_imbalance_20d_pct"] = _round(
                signed_volume / total_window_volume * 100.0
            )
        illiquidity = [
            abs(item["return_pct"]) / 100.0 / item["amount"] * 1e8
            for item in window
            if item["amount"] > 0
        ]
        if illiquidity:
            features["amihud_illiquidity_20d_per_1e8_cny"] = _round(
                sum(illiquidity) / len(illiquidity)
            )

    previous_state = previous[-1] if previous else {}
    ema_values = {}
    for period in (12, 26, 50, 120):
        field = "ema_{}".format(period)
        previous_ema = _number(previous_state.get(field))
        ema = current_close if not previous_state else previous_ema + (2.0 / (period + 1.0)) * (current_close - previous_ema)
        ema_values[field] = ema
        features[field] = _round(ema)
        if ema > 0:
            features["close_vs_ema{}_pct".format(period)] = _round(
                (current_close / ema - 1.0) * 100.0
            )
    if ema_values["ema_26"] > 0:
        features["ema12_vs_ema26_pct"] = _round(
            (ema_values["ema_12"] / ema_values["ema_26"] - 1.0) * 100.0
        )
    if len(combined) >= 25 and _number(combined[-6].get("ma_20")) > 0:
        features["ma20_slope_5d_pct"] = _round(
            (features["ma_20"] / combined[-6]["ma_20"] - 1.0) * 100.0
        )
    if len(combined) >= 80 and _number(combined[-21].get("ma_60")) > 0:
        features["ma60_slope_20d_pct"] = _round(
            (features["ma_60"] / combined[-21]["ma_60"] - 1.0) * 100.0
        )

    stoch_k = 0.0
    if len(combined) >= 14:
        price_window = combined[-14:]
        highest = max(item["high"] for item in price_window)
        lowest = min(item["low"] for item in price_window)
        if highest > lowest:
            features["stoch_14_available"] = True
            stoch_k = (current_close - lowest) / (highest - lowest) * 100.0
            prior_k = [item.get("stoch_k", stoch_k) for item in combined[-2:]]
            stoch_d = (sum(prior_k) + stoch_k) / (len(prior_k) + 1)
            features["stoch_k_14"] = _round(stoch_k)
            features["stoch_d_14"] = _round(stoch_d)
            features["stoch_j_14"] = _round(3.0 * stoch_k - 2.0 * stoch_d)
            features["williams_r_14"] = _round(
                (highest - current_close) / (highest - lowest) * -100.0
            )

    if len(combined) >= 15:
        positive_flow = 0.0
        negative_flow = 0.0
        flow_rows = combined[-15:]
        for index in range(1, len(flow_rows)):
            money_flow = flow_rows[index]["typical_price"] * flow_rows[index]["volume"]
            if flow_rows[index]["typical_price"] > flow_rows[index - 1]["typical_price"]:
                positive_flow += money_flow
            elif flow_rows[index]["typical_price"] < flow_rows[index - 1]["typical_price"]:
                negative_flow += money_flow
        if positive_flow + negative_flow > 0:
            features["mfi_14_available"] = True
            features["mfi_14"] = _round(
                100.0 * positive_flow / (positive_flow + negative_flow)
            )

        directional_rows = combined[-14:]
        range_sum = sum(item["true_range"] for item in directional_rows)
        plus_sum = sum(item["plus_dm"] for item in directional_rows)
        minus_sum = sum(item["minus_dm"] for item in directional_rows)
        if range_sum > 0:
            features["dmi_14_available"] = True
            plus_di = plus_sum / range_sum * 100.0
            minus_di = minus_sum / range_sum * 100.0
            features["plus_di_14"] = _round(plus_di)
            features["minus_di_14"] = _round(minus_di)
            dx = (
                abs(plus_di - minus_di) / (plus_di + minus_di) * 100.0
                if plus_di + minus_di > 0
                else 0.0
            )
            combined[-1]["dx"] = dx
            dx_values = [item["dx"] for item in combined[-14:] if "dx" in item]
            if len(dx_values) == 14:
                features["adx_14_available"] = True
                features["adx_14"] = _round(sum(dx_values) / len(dx_values))

    if len(combined) >= 20:
        money_flow_multiplier = [
            ((2.0 * item["close"] - item["high"] - item["low"]) / (item["high"] - item["low"])) * item["volume"]
            for item in combined[-20:]
            if item["high"] > item["low"]
        ]
        volume_window = [item["volume"] for item in combined[-20:]]
        volume_total = sum(volume_window)
        if volume_total > 0:
            features["cmf_20_available"] = True
            # Flat-range sessions contribute zero money flow while remaining in the volume denominator.
            features["cmf_20"] = _round(sum(money_flow_multiplier) / volume_total)

    if len(combined) >= 14:
        features["atr_14"] = _round(
            sum(item["true_range"] for item in combined[-14:]) / 14.0
        )
        if current_close > 0:
            features["atr_14_pct"] = _round(features["atr_14"] / current_close * 100.0)
    if len(combined) >= 15:
        changes = [
            combined[index]["close"] - combined[index - 1]["close"]
            for index in range(len(combined) - 14, len(combined))
        ]
        gains = sum(max(change, 0.0) for change in changes) / 14.0
        losses = sum(max(-change, 0.0) for change in changes) / 14.0
        features["rsi_14"] = 100.0 if losses == 0 and gains > 0 else (
            _round(100.0 - 100.0 / (1.0 + gains / losses)) if losses > 0 else 0.0
        )
        features["rsi_14_available"] = True

    ema12 = ema_values["ema_12"]
    ema26 = ema_values["ema_26"]
    macd = ema12 - ema26
    previous_signal = previous_state.get("macd_signal", macd)
    macd_signal = macd if not previous_state else previous_signal + 0.2 * (macd - previous_signal)
    features["macd"] = _round(macd)
    features["macd_signal"] = _round(macd_signal)
    features["macd_histogram"] = _round(macd - macd_signal)

    if previous_state:
        previous_streak = previous_state["streak"]
        if current_return > 0:
            streak = previous_streak + 1 if previous_streak > 0 else 1
        elif current_return < 0:
            streak = previous_streak - 1 if previous_streak < 0 else -1
        else:
            streak = 0
    else:
        streak = 1 if current_return > 0 else (-1 if current_return < 0 else 0)
    features["up_streak_days"] = max(0, streak)
    features["down_streak_days"] = max(0, -streak)

    combined[-1].update(
        {
            "ema12": ema12,
            "ema26": ema26,
            "ema_12": ema12,
            "ema_26": ema26,
            "ema_50": ema_values["ema_50"],
            "ema_120": ema_values["ema_120"],
            "macd_signal": macd_signal,
            "streak": streak,
            "stoch_k": stoch_k,
            "ma_20": _number(features.get("ma_20")),
            "ma_60": _number(features.get("ma_60")),
        }
    )
    history_by_code[stock_code] = combined[-250:]
