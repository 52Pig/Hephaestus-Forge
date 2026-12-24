# -*- coding: utf-8 -*-
"""Normalize existing daily JSONL files to quant metadata schema version 6."""

import argparse
from bisect import bisect_right
import json
import math
import os
import re
import sys
import time
from pathlib import Path

from derived_features import (
    CROSS_SECTIONAL_FIELDS,
    DERIVED_FIELDS,
    SCHEMA_VERSION,
    add_rolling_features,
    compute_daily_features,
)


DATA_ROOT = Path(r"D:\tool\dataset\source_data\quant_data")
NAME_HISTORY_PATH = DATA_ROOT / "2005" / "tushare_history" / "namechange_history_1990_20261126.json"
INDUSTRY_HISTORY_PATH = DATA_ROOT / "shared" / "sw2021_l1_membership_history.json"
DAILY_NUMERIC_FIELDS = {
    "daily_close": 0.0,
    "total_mv": 0.0,
    "circ_mv": 0.0,
    "total_share": 0.0,
    "float_share": 0.0,
    "free_share": 0.0,
    "turnover_pct": 0.0,
    "turnover_free_pct": 0.0,
    "volume_ratio": 0.0,
    "pe": 0.0,
    "pe_ttm": 0.0,
    "pb_mrq": 0.0,
    "ps": 0.0,
    "ps_ttm": 0.0,
    "dividend_yield_pct": 0.0,
    "dividend_yield_ttm_pct": 0.0,
}
INFO_METADATA_FIELDS = set(DAILY_NUMERIC_FIELDS) | {
    "name",
    "daily_basic_available",
    "turnover_source",
    "metadata_as_of_date",
    "name_as_of_date",
    "industry_as_of_date",
    "name_source",
    "industry_source",
    "sector_list_as_of_date",
    "sector_list_source",
    "industry_name",
    "sector_list",
    "metadata_source",
    "adj_factor",
    "latest_adj_factor",
    "schema_version",
}


def sanitize_json_values(value):
    if isinstance(value, float) and not math.isfinite(value):
        return 0.0
    if isinstance(value, list):
        return [sanitize_json_values(item) for item in value]
    if isinstance(value, dict):
        return {key: sanitize_json_values(item) for key, item in value.items()}
    return value


def normalize_info(stock_code, stock, info):
    old_sector_list = info.pop("xt_bk", [])
    if old_sector_list is None:
        old_sector_list = []
    if not isinstance(old_sector_list, list):
        raise ValueError("{}: xt_bk must be a list".format(stock_code))

    sector_list = info.get("sector_list", [])
    if sector_list is None:
        sector_list = []
    if not isinstance(sector_list, list):
        raise ValueError("{}: sector_list must be a list".format(stock_code))
    for sector in old_sector_list:
        if sector and sector not in sector_list:
            sector_list.append(sector)
    info["sector_list"] = sector_list

    industry_name = str(info.get("industry_name") or "")
    if not industry_name:
        for sector in sector_list:
            if isinstance(sector, str) and sector.startswith("SW1"):
                industry_name = re.sub(r"加权$", "", sector[3:])
                break
    info["industry_name"] = industry_name

    info["name"] = str(info.get("name") or stock.get("name") or "")
    info.setdefault("daily_basic_available", False)
    info.setdefault("metadata_as_of_date", "")
    info.setdefault("name_as_of_date", "")
    info.setdefault("industry_as_of_date", "")
    info.setdefault("name_source", "")
    info.setdefault("industry_source", "")
    info.setdefault("sector_list_as_of_date", "")
    info.setdefault("sector_list_source", "")
    info.setdefault("turnover_source", "dated_daily_basic" if info["daily_basic_available"] and info.get("turnover_pct") is not None else "unavailable")
    if info["daily_basic_available"]:
        for field, default in DAILY_NUMERIC_FIELDS.items():
            info.setdefault(field, default)
    else:
        info["metadata_as_of_date"] = ""
        for field in DAILY_NUMERIC_FIELDS:
            if field == "turnover_pct":
                if info["turnover_source"] != "tdx_circulating_shares":
                    info[field] = None
                continue
            info[field] = 0.0
        info["metadata_source"] = "unavailable_dated_daily_basic"
    info.setdefault("metadata_source", "unavailable_dated_daily_basic")
    info.setdefault("adj_factor", 0.0)
    info.setdefault("latest_adj_factor", 0.0)
    info["schema_version"] = SCHEMA_VERSION

    stock["code"] = stock_code
    stock["name"] = info["name"]
    return info


def load_name_history():
    if not NAME_HISTORY_PATH.is_file():
        return {}
    raw = json.loads(NAME_HISTORY_PATH.read_text(encoding="utf-8"))
    positions = {field: raw["fields"].index(field) for field in raw["fields"]}
    result = {}
    for row in raw["items"]:
        code = row[positions["ts_code"]]
        start = str(row[positions["start_date"]] or "")
        if not start:
            continue
        end = str(row[positions["end_date"]] or "99999999")
        name = str(row[positions["name"]] or "")
        result.setdefault(code, []).append((start, end, name))
    for rows in result.values():
        rows.sort(key=lambda item: item[0])
    return result


def load_industry_history():
    if not INDUSTRY_HISTORY_PATH.is_file():
        return {}
    result = json.loads(INDUSTRY_HISTORY_PATH.read_text(encoding="utf-8"))
    for rows in result.values():
        rows.sort(key=lambda item: item["in_date"])
    return result


def name_on_date(rows, trade_date):
    if not rows:
        return ""
    starts = [item[0] for item in rows]
    index = bisect_right(starts, trade_date) - 1
    if index < 0:
        return ""
    start, end, name = rows[index]
    return name if start <= trade_date <= end else ""


def industry_on_date(rows, trade_date):
    if not rows:
        return ""
    starts = [item["in_date"] for item in rows]
    index = bisect_right(starts, trade_date) - 1
    if index < 0:
        return ""
    item = rows[index]
    if item["in_date"] <= trade_date and (
        not item["out_date"] or trade_date <= item["out_date"]
    ):
        return str(item.get("industry_name") or "")
    return ""


def normalize_point_in_time_metadata(stock_code, stock, info, trade_date, names, industries):
    normalize_info(stock_code, stock, info)
    industry_name = industry_on_date(industries.get(stock_code, []), trade_date)
    historical_name = name_on_date(names.get(stock_code, []), trade_date)
    name = historical_name or str(info.get("name") or stock.get("name") or "")
    info["industry_name"] = industry_name
    info["industry_as_of_date"] = trade_date if industry_name else ""
    info["industry_source"] = "tushare.sw2021_l1_point_in_time" if industry_name else ""
    info["sector_list"] = ["SW1" + industry_name] if industry_name else []
    info["sector_list_as_of_date"] = trade_date if industry_name else ""
    info["sector_list_source"] = (
        "tushare.sw2021_l1_point_in_time" if industry_name else ""
    )
    info["name"] = name
    info["name_as_of_date"] = trade_date if historical_name else ""
    info["name_source"] = "tushare.namechange_point_in_time" if historical_name else ""
    info["schema_version"] = SCHEMA_VERSION
    stock["code"] = stock_code
    stock["name"] = name


def normalize_line(
    line, path, line_number, previous_close_by_code, rolling_history, names, industries
):
    try:
        record = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("{}:{}: invalid UTF-8 JSONL record".format(path.name, line_number)) from error
    if not isinstance(record, dict) or len(record) != 1:
        raise ValueError("{}:{}: invalid JSONL record".format(path.name, line_number))
    stock_code, stock = next(iter(record.items()))
    stock = sanitize_json_values(stock)
    record[stock_code] = stock
    if not isinstance(stock, dict):
        raise ValueError("{}:{}: stock must be an object".format(path.name, line_number))
    info = stock.get("i")
    minute_data = stock.get("d")
    if not isinstance(info, dict) or not isinstance(minute_data, list):
        raise ValueError("{}:{}: i and d must be present".format(path.name, line_number))
    trade_date = path.stem[-8:]
    normalize_point_in_time_metadata(
        stock_code, stock, info, trade_date, names, industries
    )
    derived = compute_daily_features(
        stock_code,
        trade_date,
        minute_data,
        info["adj_factor"],
        info["latest_adj_factor"],
        previous_close_by_code.get(stock_code),
        info.get("sector_list", []),
        transform=((info["adjustment_weight"], info["adjustment_offset"])
                   if info.get("adjustment_basis") == "corporate_action_front_adjusted" else None),
    )
    info.update(derived)
    add_rolling_features(stock_code, info, rolling_history)
    previous_close_by_code[stock_code] = derived["bar_close"]
    expected_fields = INFO_METADATA_FIELDS | set(DERIVED_FIELDS)
    for field in set(info) - expected_fields:
        info.pop(field)
    if set(info) != expected_fields:
        raise ValueError(
            "{}:{}: normalized i-field set does not match schema version {}".format(
                path.name, line_number, SCHEMA_VERSION
            )
        )
    return (
        json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        + b"\n"
    )


def percentile_ranks(values):
    if not values:
        return {}
    ordered = sorted(values.items(), key=lambda item: item[1])
    ranks = {}
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        percentile = (
            (index + (end - index - 1) / 2.0) / (len(ordered) - 1) * 100.0
            if len(ordered) > 1
            else 50.0
        )
        for code, _ in ordered[index:end]:
            ranks[code] = round(percentile, 6)
        index = end
    return ranks


def add_cross_sectional_features(path, trade_date, started):
    per_stock = {}
    return_values = {}
    turnover_values = {}
    amount_values = {}
    sector_returns = {}
    market_returns = []

    with path.open("rb") as source:
        for line_number, line in enumerate(source, 1):
            if time.monotonic() - started > 14400:
                raise TimeoutError("cross-sectional feature pass exceeded four hours")
            record = json.loads(line.decode("utf-8"))
            if not isinstance(record, dict) or len(record) != 1:
                raise ValueError("{}:{} invalid JSONL record".format(path.name, line_number))
            code, stock = next(iter(record.items()))
            info = stock.get("i")
            if not isinstance(info, dict):
                raise ValueError("{}:{} missing i metadata".format(path.name, line_number))
            has_trade = bool(info.get("has_trade"))
            return_pct = float(info.get("daily_pct_chg", 0.0) or 0.0)
            turnover_pct = float(info.get("turnover_pct", 0.0) or 0.0)
            amount = float(info.get("daily_amount", 0.0) or 0.0)
            sector = str(info.get("industry_name") or "")
            sector_is_dated = str(info.get("industry_as_of_date") or "") == trade_date
            sector = sector if sector_is_dated else ""
            per_stock[code] = (return_pct, sector)
            if has_trade:
                return_values[code] = return_pct
                market_returns.append(return_pct)
                if sector:
                    sector_returns.setdefault(sector, {})[code] = return_pct
            if has_trade and info.get("turnover_pct") is not None and (
                info.get("daily_basic_available") or info.get("turnover_source") == "tdx_circulating_shares"
            ):
                turnover_values[code] = turnover_pct
            if has_trade and amount > 0:
                amount_values[code] = amount

    return_ranks = percentile_ranks(return_values)
    turnover_ranks = percentile_ranks(turnover_values)
    amount_ranks = percentile_ranks(amount_values)
    sector_ranks = {
        sector: percentile_ranks(values) for sector, values in sector_returns.items()
    }
    market_mean = sum(market_returns) / len(market_returns) if market_returns else 0.0
    sorted_market_returns = sorted(market_returns)
    if sorted_market_returns:
        middle = len(sorted_market_returns) // 2
        market_median = (
            sorted_market_returns[middle]
            if len(sorted_market_returns) % 2
            else (sorted_market_returns[middle - 1] + sorted_market_returns[middle]) / 2.0
        )
        advance_ratio = sum(value > 0 for value in market_returns) / len(market_returns) * 100.0
        decline_ratio = sum(value < 0 for value in market_returns) / len(market_returns) * 100.0
    else:
        market_median = 0.0
        advance_ratio = 0.0
        decline_ratio = 0.0
    sector_means = {
        sector: sum(values.values()) / len(values)
        for sector, values in sector_returns.items()
        if values
    }

    cross_path = path.with_name(path.name + ".cross.tmp")
    if cross_path.exists():
        raise FileExistsError(str(cross_path))
    try:
        with path.open("rb") as source, cross_path.open("wb") as target:
            for line_number, line in enumerate(source, 1):
                if time.monotonic() - started > 14400:
                    raise TimeoutError("cross-sectional feature pass exceeded four hours")
                record = json.loads(line.decode("utf-8"))
                code, stock = next(iter(record.items()))
                info = stock["i"]
                _, sector = per_stock[code]
                sector_values = sector_returns.get(sector, {})
                sector_mean = sector_means.get(sector, 0.0)
                cross = dict(CROSS_SECTIONAL_FIELDS)
                cross.update(
                    {
                        "cross_section_available": len(per_stock) > 1,
                        "market_return_rank_available": code in return_ranks,
                        "market_turnover_rank_available": code in turnover_ranks,
                        "market_amount_rank_available": code in amount_ranks,
                        "sector_return_rank_available": bool(sector) and code in sector_ranks.get(sector, {}),
                        "market_universe_count": len(per_stock),
                        "market_mean_return_pct": round(market_mean, 6),
                        "market_median_return_pct": round(market_median, 6),
                        "market_advance_ratio_pct": round(advance_ratio, 6),
                        "market_decline_ratio_pct": round(decline_ratio, 6),
                        "sector_universe_count": len(sector_values),
                    }
                )
                if code in return_ranks:
                    cross["market_return_rank_pct"] = return_ranks[code]
                if code in turnover_ranks:
                    cross["market_turnover_rank_pct"] = turnover_ranks[code]
                if code in amount_ranks:
                    cross["market_amount_rank_pct"] = amount_ranks[code]
                if sector:
                    cross["sector_mean_return_pct"] = round(sector_mean, 6)
                    cross["sector_return_vs_market_pct"] = round(sector_mean - market_mean, 6)
                    cross["sector_return_rank_pct"] = sector_ranks.get(sector, {}).get(code, 0.0)
                info.update(cross)
                target.write(
                    json.dumps(
                        record, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                    ).encode("utf-8")
                    + b"\n"
                )
            target.flush()
            os.fsync(target.fileno())
        os.replace(cross_path, path)
    except Exception:
        if cross_path.exists():
            cross_path.unlink()
        raise


def normalize_year(year, previous_close_by_code=None, rolling_history=None):
    year_text = str(year)
    year_dir = DATA_ROOT / year_text
    daily_files = sorted(year_dir.glob("hs_quant_base_*.json"))
    if not daily_files:
        raise FileNotFoundError("No daily JSONL files found for {}".format(year_text))

    stats = {"year": year, "daily_files": 0, "stock_days": 0, "schema_version": SCHEMA_VERSION}
    started = time.monotonic()
    if previous_close_by_code is None:
        previous_close_by_code = {}
    if rolling_history is None:
        rolling_history = {}
    names = load_name_history()
    industries = load_industry_history()

    for file_index, path in enumerate(daily_files, 1):
        temp_path = path.with_name(path.name + ".schema6.tmp")
        if temp_path.exists():
            raise FileExistsError("Temporary output already exists: {}".format(temp_path))

        try:
            with path.open("rb") as source, temp_path.open("wb") as target:
                for line_number, line in enumerate(source, 1):
                    if time.monotonic() - started > 14400:
                        raise TimeoutError("schema normalization exceeded four hours")
                    target.write(
                        normalize_line(
                            line,
                            path,
                            line_number,
                            previous_close_by_code,
                            rolling_history,
                            names,
                            industries,
                        )
                    )
                    stats["stock_days"] += 1
                target.flush()
                os.fsync(target.fileno())
            add_cross_sectional_features(temp_path, path.stem[-8:], started)
            os.replace(temp_path, path)
            stats["daily_files"] += 1
            if file_index % 25 == 0 or file_index == len(daily_files):
                print(
                    "{} normalized {}/{} daily files".format(
                        year_text, file_index, len(daily_files)
                    ),
                    flush=True,
                )
        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise

    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    year_group = parser.add_mutually_exclusive_group(required=True)
    year_group.add_argument("--year", type=int)
    year_group.add_argument("--start-year", type=int)
    parser.add_argument("--end-year", type=int)
    args = parser.parse_args()
    if args.year is not None:
        if args.year < 1990 or args.year > 2099 or args.end_year is not None:
            raise ValueError("use --year alone with a year between 1990 and 2099")
        print(json.dumps(normalize_year(args.year), ensure_ascii=False, indent=2), flush=True)
        return 0
    end_year = args.end_year if args.end_year is not None else args.start_year
    if args.start_year < 1990 or end_year > 2099 or end_year < args.start_year:
        raise ValueError("year range must be within 1990..2099 and end after start")
    previous_close_by_code = {}
    rolling_history = {}
    previous_processed_year = None
    for year in range(args.start_year, end_year + 1):
        year_dir = DATA_ROOT / str(year)
        if not year_dir.is_dir() or not any(year_dir.glob("hs_quant_base_*.json")):
            previous_close_by_code.clear()
            rolling_history.clear()
            previous_processed_year = None
            print("{} skipped: no daily JSONL files".format(year), flush=True)
            continue
        if previous_processed_year is not None and year != previous_processed_year + 1:
            previous_close_by_code.clear()
            rolling_history.clear()
        stats = normalize_year(year, previous_close_by_code, rolling_history)
        print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
        previous_processed_year = year
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print("ERROR: {}".format(error), file=sys.stderr, flush=True)
        sys.exit(1)
