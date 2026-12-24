# -*- coding: utf-8 -*-
"""Convert per-stock minute CSV files into daily quant JSONL files.

Historical fundamental metadata must be supplied as dated snapshots. The
current Eastmoney/TDX quote endpoint cannot provide 2005 point-in-time values.
"""

import argparse
import csv
import json
import math
import os
import re
import shutil
import time
from bisect import bisect_right
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from corporate_actions import SNAPSHOT, load_histories
from derived_features import (
    DERIVED_FIELDS,
    SCHEMA_VERSION,
    add_rolling_features,
    compute_daily_features,
)
from normalize_quant_schema import add_cross_sectional_features


SOURCE_DEFAULT = Path(r"D:\BaiduNetdiskDownload\2005")
TARGET_ROOT_DEFAULT = Path(r"D:\tool\dataset\source_data\quant_data")
FACTOR_DIR_DEFAULT = (
    Path(r"D:\BaiduNetdiskDownload")
    / "\u590d\u6743"
    / "Tushare历史复权因子-20261127"
)
LATEST_FACTOR_DEFAULT = (
    Path(r"D:\BaiduNetdiskDownload")
    / "\u590d\u6743"
    / "\u590d\u6743\u56e0\u5b50"
    / "2026"
    / "2026-11"
    / "2026-11-30"
    / "2026-11-30.csv"
)
REQUIRED_COLUMNS = {
    "trade_time",
    "open",
    "high",
    "low",
    "close",
    "vol",
    "amount",
}
# Explicitly excluded source symbols: two bonds and the user-rejected 600849
# history, which is not verifiable as Shanghai Shenbei in the available feeds.
EXCLUDED_SOURCE_CODES = {"000022.SZ", "000043.SZ", "600849.SH"}
UNKNOWN_METADATA = {
    "name": "",
    "daily_basic_available": False,
    "metadata_as_of_date": "",
    "name_as_of_date": "",
    "industry_as_of_date": "",
    "name_source": "",
    "industry_source": "",
    "sector_list_as_of_date": "",
    "sector_list_source": "",
    "daily_close": 0.0,
    "total_mv": 0.0,
    "circ_mv": 0.0,
    "total_share": 0.0,
    "float_share": 0.0,
    "free_share": 0.0,
    "turnover_pct": None,
    "turnover_free_pct": 0.0,
    "volume_ratio": 0.0,
    "pe": 0.0,
    "pe_ttm": 0.0,
    "pb_mrq": 0.0,
    "ps": 0.0,
    "ps_ttm": 0.0,
    "dividend_yield_pct": 0.0,
    "dividend_yield_ttm_pct": 0.0,
    "industry_name": "",
    "sector_list": [],
    "schema_version": SCHEMA_VERSION,
    "metadata_source": "tushare.daily_basic",
}


def normalize_date(value: Any) -> str:
    """Return a date as YYYYMMDD or raise ValueError."""
    date_text = str(value).strip().replace("-", "")
    if not re.fullmatch(r"\d{8}", date_text):
        raise ValueError(f"invalid date: {value!r}")
    datetime.strptime(date_text, "%Y%m%d")
    return date_text


def select_source_files(source_dir: Path) -> Tuple[List[Path], List[Path]]:
    all_files = sorted(source_dir.glob("*.csv"))
    excluded = [path for path in all_files if path.stem in EXCLUDED_SOURCE_CODES]
    included = [path for path in all_files if path.stem not in EXCLUDED_SOURCE_CODES]
    return included, excluded


def finite_number(value: Any, field: str, context: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context}: invalid {field}={value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"{context}: non-finite {field}={value!r}")
    return number


def load_latest_factors(path: Path) -> Tuple[Dict[str, float], str]:
    """Load the dated Tushare latest-factor CSV used as the adjustment anchor."""
    with path.open("r", encoding="gb18030", newline="") as source:
        reader = csv.DictReader(source)
        required = {"code", "date", "adj_factor"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"latest-factor CSV must contain {sorted(required)}: {path}"
            )
        result = {}
        dates = set()
        for row_number, row in enumerate(reader, start=2):
            code = str(row.get("code") or "").strip()
            if not code:
                raise ValueError(f"{path}:{row_number}: empty stock code")
            date_text = normalize_date(row.get("date", ""))
            factor = finite_number(
                row.get("adj_factor"), "latest_adj_factor", f"{path}:{row_number}"
            )
            if factor <= 0:
                raise ValueError(
                    f"{path}:{row_number}: adjustment factor must be positive"
                )
            if code in result:
                raise ValueError(f"{path}:{row_number}: duplicate latest factor for {code}")
            result[code] = factor
            dates.add(date_text)
    if not result:
        raise ValueError(f"latest-factor CSV is empty: {path}")
    if len(dates) != 1:
        raise ValueError(f"latest-factor CSV must contain one as-of date: {path}")
    return result, dates.pop()


def load_factor_series(
    factor_dir: Path,
    stock_code: str,
    latest_factors: Dict[str, float],
    latest_factor_date: str,
) -> Tuple[List[str], List[float], float]:
    if "复权因子-8月24" in str(factor_dir):
        raise ValueError(
            "Refusing the superseded factor directory: {}".format(factor_dir)
        )
    path = factor_dir / f"{stock_code}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"missing adjustment-factor file for {stock_code}: {path}")

    factors = {}
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not {"code", "date", "adj_factor"}.issubset(reader.fieldnames):
            raise ValueError(f"invalid adjustment-factor CSV columns: {path}")
        for row_number, row in enumerate(reader, start=2):
            try:
                row_code = str(row.get("code") or "").strip()
                if row_code != stock_code:
                    raise ValueError(f"unexpected code {row_code!r}")
                date_text = normalize_date(row.get("date", ""))
                factor = finite_number(
                    row.get("adj_factor"), "adj_factor", f"{path}:{row_number}"
                )
            except ValueError as error:
                raise ValueError(f"invalid adjustment-factor row {path}:{row_number}") from error
            if factor <= 0 or date_text in factors:
                raise ValueError(f"invalid or conflicting adjustment factor {path}:{row_number}")
            if date_text > latest_factor_date:
                raise ValueError(
                    f"adjustment-factor row is newer than anchor {latest_factor_date}: "
                    f"{path}:{row_number}"
                )
            factors[date_text] = factor

    if not factors:
        raise ValueError(f"no valid adjustment factors in {path}")

    dates = sorted(factors)
    values = [factors[date_text] for date_text in dates]
    latest_factor = latest_factors.get(stock_code, values[-1])
    if latest_factor_date in factors and stock_code in latest_factors:
        if factors[latest_factor_date] != latest_factor:
            raise ValueError(
                f"latest factor mismatch for {stock_code} on {latest_factor_date}: "
                f"history={factors[latest_factor_date]}, anchor={latest_factor}"
            )
    return dates, values, latest_factor


def metadata_number(value: Any) -> float:
    if value is None or value == "":
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def load_metadata_snapshots(path: Optional[Path]) -> Dict[str, List[dict]]:
    """Load code-keyed, dated metadata snapshots.

    Expected JSON shape:
    {
      "000001.SZ": [
        {
          "as_of_date": "20050104",
          "name": "Example",
          "total_mv": 123000000,
          "circ_mv": 100000000,
          "pe_ttm": 12.3,
          "pb_mrq": 1.2
        }
      ]
    }
    Values are selected only when as_of_date <= the trading date.
    Market-cap values are in yuan.
    """
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as source:
        raw = json.load(source)
    if not isinstance(raw, dict):
        raise ValueError(f"metadata JSON must be an object: {path}")

    snapshots_by_code = {}
    for stock_code, snapshots in raw.items():
        if isinstance(snapshots, dict):
            snapshots = [snapshots]
        if not isinstance(snapshots, list):
            raise ValueError(f"metadata snapshots for {stock_code} must be a list")

        normalized = []
        for snapshot in snapshots:
            if not isinstance(snapshot, dict) or "as_of_date" not in snapshot:
                raise ValueError(
                    f"each metadata snapshot for {stock_code} requires as_of_date"
                )
            normalized.append(
                {
                    "as_of_date": normalize_date(snapshot["as_of_date"]),
                    "has_daily_basic": bool(snapshot.get("has_daily_basic", True)),
                    "daily_basic_available": bool(snapshot.get("has_daily_basic", True)),
                    "metadata_as_of_date": normalize_date(snapshot["as_of_date"]),
                    "name": str(snapshot.get("name") or ""),
                    "name_as_of_date": (
                        normalize_date(snapshot["as_of_date"])
                        if snapshot.get("name")
                        else ""
                    ),
                    "industry_as_of_date": (
                        normalize_date(snapshot["as_of_date"])
                        if snapshot.get("industry_name")
                        else ""
                    ),
                    "name_source": str(
                        snapshot.get("name_source")
                        or ("tushare.namechange" if snapshot.get("name") else "")
                    ),
                    "industry_source": str(
                        snapshot.get("industry_source")
                        or (
                            "tushare.sw2021_l1"
                            if snapshot.get("industry_name")
                            else ""
                        )
                    ),
                    "sector_list_as_of_date": (
                        normalize_date(snapshot["as_of_date"])
                        if snapshot.get("sector_list") or snapshot.get("xt_bk")
                        else ""
                    ),
                    "sector_list_source": str(
                        snapshot.get("sector_list_source")
                        or (
                            "tushare.sw2021_l1"
                            if snapshot.get("sector_list") or snapshot.get("xt_bk")
                            else ""
                        )
                    ),
                    "daily_close": metadata_number(snapshot.get("daily_close")),
                    "total_mv": metadata_number(snapshot.get("total_mv")),
                    "circ_mv": metadata_number(snapshot.get("circ_mv")),
                    "total_share": metadata_number(snapshot.get("total_share")),
                    "float_share": metadata_number(snapshot.get("float_share")),
                    "free_share": metadata_number(snapshot.get("free_share")),
                    "turnover_pct": (metadata_number(snapshot["turnover_pct"])
                                     if snapshot.get("turnover_pct") is not None else None),
                    "turnover_free_pct": metadata_number(snapshot.get("turnover_free_pct")),
                    "volume_ratio": metadata_number(snapshot.get("volume_ratio")),
                    "pe": metadata_number(snapshot.get("pe")),
                    "pe_ttm": metadata_number(snapshot.get("pe_ttm")),
                    "pb_mrq": metadata_number(
                        snapshot.get("pb_mrq", snapshot.get("pb"))
                    ),
                    "ps": metadata_number(snapshot.get("ps")),
                    "ps_ttm": metadata_number(snapshot.get("ps_ttm")),
                    "dividend_yield_pct": metadata_number(snapshot.get("dividend_yield_pct")),
                    "dividend_yield_ttm_pct": metadata_number(snapshot.get("dividend_yield_ttm_pct")),
                    "industry_name": str(snapshot.get("industry_name") or ""),
                    "sector_list": list(
                        snapshot.get("sector_list", snapshot.get("xt_bk", [])) or []
                    ),
                    "schema_version": int(snapshot.get("schema_version", SCHEMA_VERSION)),
                    "metadata_source": str(snapshot.get("metadata_source") or "tushare.daily_basic"),
                }
            )
        normalized.sort(key=lambda item: item["as_of_date"])
        dates = [item["as_of_date"] for item in normalized]
        if len(dates) != len(set(dates)):
            raise ValueError(f"duplicate metadata snapshot dates for {stock_code}")
        snapshots_by_code[str(stock_code)] = normalized
    return snapshots_by_code


def metadata_for_date(
    stock_code: str, trade_date: str, snapshots_by_code: Dict[str, List[dict]]
) -> Tuple[dict, bool]:
    snapshots = snapshots_by_code.get(stock_code, [])
    if not snapshots:
        return dict(UNKNOWN_METADATA), False
    dates = [item["as_of_date"] for item in snapshots]
    index = bisect_right(dates, trade_date) - 1
    if index < 0:
        return dict(UNKNOWN_METADATA), False
    snapshot = snapshots[index]
    return {key: snapshot[key] for key in UNKNOWN_METADATA}, snapshot["has_daily_basic"]


def read_source_rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError(f"{path}: missing required columns {sorted(REQUIRED_COLUMNS)}")
        for line_number, row in enumerate(reader, start=2):
            yield line_number, row


def make_minute_data(stock_code: str, date_text: str, rows: Sequence[tuple],
                     weight: float, offset: float,
                     correction_counts: Optional[Dict[str, int]] = None,
                     correction_examples: Optional[List[dict]] = None) -> List[list]:
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError(f"{stock_code} {date_text}: invalid front-adjustment weight")

    output = []
    previous_close = None
    for stamp, open_price, high, low, close, volume, amount in rows:
        raw_high, raw_low = high, low
        high = max(high, open_price, close)
        low = min(low, open_price, close)
        if high != raw_high or low != raw_low:
            if correction_counts is not None:
                correction_counts[stock_code] = correction_counts.get(stock_code, 0) + 1
            if correction_examples is not None and len(correction_examples) < 100:
                correction_examples.append({
                    "code": stock_code,
                    "timestamp": stamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "source_open": open_price,
                    "source_high": raw_high,
                    "source_low": raw_low,
                    "source_close": close,
                    "output_high": high,
                    "output_low": low,
                })
        open_price = open_price * weight + offset
        high = high * weight + offset
        low = low * weight + offset
        close = close * weight + offset

        if not math.isclose(volume, round(volume), rel_tol=0.0, abs_tol=1e-8):
            raise ValueError(f"{stock_code} {stamp}: non-integral volume {volume}")

        if previous_close:
            change_rate = (close - previous_close) / abs(previous_close) * 100.0
            change_amount = close - previous_close
        else:
            change_rate = 0.0
            change_amount = 0.0

        output.append(
            [
                stamp.strftime("%Y%m%d%H%M%S"),
                round(open_price, 4),
                round(close, 4),
                round(high, 4),
                round(low, 4),
                int(round(volume)),
                round(amount, 4),
                round(abs(high - low), 4),
                round(change_rate, 4),
                round(change_amount, 4),
                0.0,
            ]
        )
        previous_close = close
    return output


def validate_daily_output(
    stage_dir: Path,
    year: str,
    expected_records: int,
    expected_minutes: int,
    started: float,
) -> Tuple[int, int, int]:
    daily_files = sorted(stage_dir.glob("hs_quant_base_*.json"))
    if not daily_files:
        raise RuntimeError("no daily JSONL files were produced")

    record_count = 0
    minute_count = 0
    for path in daily_files:
        date_text = path.stem[-8:]
        if not date_text.startswith(year):
            raise RuntimeError(f"unexpected output date: {path.name}")
        seen_codes = set()
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if time.monotonic() - started > 7200:
                    raise TimeoutError("output validation exceeded the 2 hour limit")
                item = json.loads(line)
                if not isinstance(item, dict) or len(item) != 1:
                    raise RuntimeError(f"{path.name}:{line_number}: invalid JSONL row")
                stock_code, stock = next(iter(item.items()))
                if stock_code in seen_codes:
                    raise RuntimeError(f"{path.name}:{line_number}: duplicate {stock_code}")
                seen_codes.add(stock_code)

                info = stock.get("i")
                if not isinstance(info, dict):
                    raise RuntimeError(f"{path.name}:{line_number}: i must be an object")
                required_info = {
                    "name",
                    "daily_basic_available",
                    "metadata_as_of_date",
                    "name_as_of_date",
                    "industry_as_of_date",
                    "name_source",
                    "industry_source",
                    "sector_list_as_of_date",
                    "sector_list_source",
                    "daily_close",
                    "total_mv",
                    "circ_mv",
                    "total_share",
                    "float_share",
                    "free_share",
                    "turnover_pct",
                    "turnover_free_pct",
                    "volume_ratio",
                    "pe",
                    "pe_ttm",
                    "pb_mrq",
                    "ps",
                    "ps_ttm",
                    "dividend_yield_pct",
                    "dividend_yield_ttm_pct",
                    "industry_name",
                    "sector_list",
                    "schema_version",
                    "metadata_source",
                    "adj_factor",
                    "latest_adj_factor",
                }
                required_info.update(DERIVED_FIELDS)
                required_info.add("turnover_source")
                if set(info) != required_info:
                    missing_fields = sorted(required_info - set(info))
                    extra_fields = sorted(set(info) - required_info)
                    raise RuntimeError(
                        f"{path.name}:{line_number}: unexpected i fields; "
                        f"missing={missing_fields}, extra={extra_fields}"
                    )
                if stock.get("name") != info["name"] or stock.get("code") != stock_code:
                    raise RuntimeError(f"{path.name}:{line_number}: inconsistent code/name")
                minute_data = stock.get("d")
                if not isinstance(minute_data, list) or not minute_data:
                    raise RuntimeError(f"{path.name}:{line_number}: missing minute data")
                previous_time = ""
                for minute in minute_data:
                    if len(minute) != 11 or not minute[0].startswith(date_text):
                        raise RuntimeError(f"{path.name}:{line_number}: invalid minute row")
                    if minute[0] < previous_time:
                        raise RuntimeError(f"{path.name}:{line_number}: unsorted minute rows")
                    previous_time = minute[0]
                record_count += 1
                minute_count += len(minute_data)

    if record_count != expected_records or minute_count != expected_minutes:
        raise RuntimeError(
            f"output counts changed: stock-days {record_count}/{expected_records}, "
            f"minutes {minute_count}/{expected_minutes}"
        )
    return len(daily_files), record_count, minute_count


def publish_output(stage_dir: Path, target_dir: Path, overwrite: bool) -> Optional[Path]:
    backup_dir = None
    if target_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"output directory already exists: {target_dir}. Use --overwrite to replace it."
            )
        backup_dir = target_dir.parent / f".{target_dir.name}.backup_{os.getpid()}"
        if backup_dir.exists():
            raise FileExistsError(f"backup directory already exists: {backup_dir}")
        os.rename(target_dir, backup_dir)
        try:
            os.rename(stage_dir, target_dir)
        except Exception:
            os.rename(backup_dir, target_dir)
            raise
        return backup_dir

    os.rename(stage_dir, target_dir)
    return backup_dir


def parse_source_data(
    source_dir: Path,
    target_root: Path,
    factor_dir: Path,
    latest_factor_file: Path,
    metadata_file: Optional[Path] = None,
    overwrite: bool = False,
    actions_file: Path = SNAPSHOT,
) -> dict:
    year = source_dir.name
    if not re.fullmatch(r"20\d{2}", year):
        raise ValueError(f"source directory name must be a year, got {year!r}")

    target_dir = target_root / year
    target_has_daily_output = target_dir.exists() and any(
        target_dir.glob("hs_quant_base_*.json")
    )
    metadata_only_target = (
        target_dir.is_dir()
        and not target_has_daily_output
        and (target_dir / "tushare_history").is_dir()
    )
    source_files, excluded_source_files = select_source_files(source_dir)
    if not source_files:
        raise FileNotFoundError(f"no CSV files found in {source_dir}")

    source_codes = {path.stem for path in source_files}
    missing_factor_files = sorted(
        code for code in source_codes if not (factor_dir / f"{code}.csv").is_file()
    )
    missing_inputs = []
    if missing_factor_files:
        missing_inputs.append(
            f"per-stock adjustment-factor CSVs ({len(missing_factor_files)}): "
            + ", ".join(missing_factor_files[:20])
            + (" ..." if len(missing_factor_files) > 20 else "")
        )
    if missing_inputs:
        raise ValueError("missing required inputs; " + "; ".join(missing_inputs))
    latest_factors, latest_factor_date = load_latest_factors(latest_factor_file)
    if target_dir.exists() and not overwrite and not metadata_only_target:
        raise FileExistsError(f"output directory already exists: {target_dir}")
    metadata = load_metadata_snapshots(metadata_file)
    stage_dir = target_root / f".{year}.staging_{os.getpid()}"
    if stage_dir.exists():
        raise FileExistsError(f"staging directory already exists: {stage_dir}")
    stage_dir.mkdir(parents=True, exist_ok=False)

    handles = {}
    previous_daily_close = {}
    rolling_history = {}
    stats = {
        "files_processed": 0,
        "non_equity_files_excluded": [path.name for path in excluded_source_files],
        "blank_rows_skipped": 0,
        "stock_days": 0,
        "minute_rows": 0,
        "stock_days_without_metadata": 0,
        "files_missing_latest_factors": sorted(source_codes - set(latest_factors)),
        "ohlc_envelope_correction_count": 0,
        "ohlc_envelope_corrections_by_code": {},
        "ohlc_envelope_correction_examples": [],
    }
    started = time.monotonic()

    def write_day(
        stock_code: str,
        trade_date: str,
        day_rows: Sequence[tuple],
        factor_dates: Sequence[str],
        factor_values: Sequence[float],
        latest_factor: float,
    ) -> None:
        if not day_rows:
            return
        factor_index = bisect_right(factor_dates, trade_date) - 1
        if factor_index < 0:
            raise ValueError(
                f"{stock_code} {trade_date}: no adjustment factor on or before date"
            )
        adj_factor = factor_values[factor_index]
        # Use the dated adjustment-factor series directly.  Corporate-action
        # snapshots are intentionally not part of the price path.
        weight = adj_factor / latest_factor if latest_factor > 0 else 0.0
        offset = 0.0
        minute_data = make_minute_data(
            stock_code,
            trade_date,
            day_rows,
            weight,
            offset,
            stats["ohlc_envelope_corrections_by_code"],
            stats["ohlc_envelope_correction_examples"],
        )
        basic_info, has_metadata = metadata_for_date(
            stock_code, trade_date, metadata
        )
        volume = sum(row[5] for row in minute_data)
        reported_turnover = basic_info.get("turnover_pct")
        if (has_metadata and basic_info.get("metadata_as_of_date") == trade_date
                and reported_turnover is not None and (reported_turnover > 0 or volume == 0)):
            basic_info["turnover_source"] = "dated_daily_basic"
        else:
            basic_info["turnover_pct"] = None
            basic_info["turnover_source"] = ("tdx_circulating_shares"
                                             if basic_info["turnover_pct"] is not None else "unavailable")
        if not has_metadata:
            stats["stock_days_without_metadata"] += 1
        stock_data = {
            "i": {
                **basic_info,
                "adj_factor": adj_factor,
                "latest_adj_factor": latest_factor,
            },
            "d": minute_data,
            "code": stock_code,
            "name": basic_info["name"],
        }
        stock_data["i"].update(
            compute_daily_features(
                stock_code,
                trade_date,
                minute_data,
                adj_factor,
                latest_factor,
                previous_daily_close.get(stock_code),
                basic_info.get("sector_list", []),
                transform=(weight, offset),
            )
        )
        stock_data["i"]["schema_version"] = SCHEMA_VERSION
        add_rolling_features(stock_code, stock_data["i"], rolling_history)
        previous_daily_close[stock_code] = stock_data["i"]["bar_close"]

        handle = handles.get(trade_date)
        if handle is None:
            output_path = stage_dir / f"hs_quant_base_{trade_date}.json"
            handle = output_path.open("a", encoding="utf-8", newline="\n")
            handles[trade_date] = handle
        handle.write(
            json.dumps(
                {stock_code: stock_data},
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )
        stats["stock_days"] += 1
        stats["minute_rows"] += len(minute_data)
        stats["ohlc_envelope_correction_count"] = sum(
            stats["ohlc_envelope_corrections_by_code"].values()
        )

    try:
        for file_index, csv_path in enumerate(source_files, start=1):
            stock_code = csv_path.stem
            factor_dates, factor_values, latest_factor = load_factor_series(
                factor_dir, stock_code, latest_factors, latest_factor_date
            )

            current_date = None
            day_rows = []
            previous_timestamp = None

            for line_number, row in read_source_rows(csv_path):
                if time.monotonic() - started > 7200:
                    raise TimeoutError("source parsing exceeded the 2 hour limit")
                try:
                    stamp = datetime.strptime(
                        row["trade_time"], "%Y-%m-%d %H:%M:%S"
                    )
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"{csv_path}:{line_number}: invalid trade_time"
                    ) from error

                if previous_timestamp is not None and stamp <= previous_timestamp:
                    raise ValueError(
                        f"{csv_path}:{line_number}: timestamps are duplicated or unsorted"
                    )
                previous_timestamp = stamp

                raw_values = [
                    row.get(column)
                    for column in ("open", "high", "low", "close", "vol", "amount")
                ]
                if all(value is None or not str(value).strip() for value in raw_values):
                    stats["blank_rows_skipped"] += 1
                    continue
                if any(value is None or not str(value).strip() for value in raw_values):
                    raise ValueError(
                        f"{csv_path}:{line_number}: partially empty numeric row"
                    )

                values = [
                    finite_number(value, column, f"{csv_path}:{line_number}")
                    for column, value in zip(
                        ("open", "high", "low", "close", "vol", "amount"),
                        raw_values,
                    )
                ]
                open_price, high, low, close, volume, amount = values
                if (
                    min(open_price, high, low, close) <= 0
                    or volume < 0
                    or amount < 0
                ):
                    raise ValueError(
                        f"{csv_path}:{line_number}: prices must be positive and "
                        "volume/amount non-negative"
                    )
                trade_date = stamp.strftime("%Y%m%d")
                if current_date is not None and trade_date != current_date:
                    write_day(
                        stock_code,
                        current_date,
                        day_rows,
                        factor_dates,
                        factor_values,
                        latest_factor,
                    )
                    day_rows = []
                current_date = trade_date
                day_rows.append((stamp, *values))

            if current_date is not None:
                write_day(
                    stock_code,
                    current_date,
                    day_rows,
                    factor_dates,
                    factor_values,
                    latest_factor,
                )

            stats["files_processed"] += 1
            if file_index % 50 == 0 or file_index == len(source_files):
                elapsed = time.monotonic() - started
                print(
                    f"Processed {file_index}/{len(source_files)} files, "
                    f"{stats['stock_days']} stock-days, "
                    f"{stats['minute_rows']} minute rows, {elapsed:.1f}s",
                    flush=True,
                )

        for handle in handles.values():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        handles.clear()

        for output_path in sorted(stage_dir.glob("hs_quant_base_*.json")):
            add_cross_sectional_features(output_path, output_path.stem[-8:], started)

        daily_files, records, minutes = validate_daily_output(
            stage_dir,
            year,
            stats["stock_days"],
            stats["minute_rows"],
            started,
        )
        if metadata_only_target:
            # Keep the existing dated metadata directory in place. Moving the
            # generated daily files individually avoids renaming a non-empty
            # directory on Windows, where antivirus/indexer handles can make
            # that final directory rename fail even after all parser handles
            # are closed.
            for item in sorted(stage_dir.iterdir()):
                if item.name == "tushare_history":
                    continue
                destination = target_dir / item.name
                if destination.exists():
                    raise FileExistsError(
                        f"metadata-only target already contains output: {destination}"
                    )
                os.replace(item, destination)
            shutil.rmtree(stage_dir)
            backup_dir = None
        else:
            backup_dir = publish_output(stage_dir, target_dir, overwrite)
        stats.update(
            {
                "target_dir": str(target_dir),
                "daily_files": daily_files,
                "stock_days": records,
                "minute_rows": minutes,
                "backup_dir": str(backup_dir) if backup_dir else None,
                "adjustment_inputs": {
                    "factor_dir": str(factor_dir),
                    "latest_factor_file": str(latest_factor_file),
                    "actions_file": str(actions_file),
                },
            }
        )
        return stats
    except Exception:
        for handle in handles.values():
            try:
                handle.close()
            except Exception:
                pass
        resolved_root = target_root.resolve()
        resolved_stage = stage_dir.resolve()
        if (
            resolved_stage.parent == resolved_root
            and resolved_stage.name == f".{year}.staging_{os.getpid()}"
        ):
            shutil.rmtree(resolved_stage, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse per-stock minute CSV files into daily front-adjusted JSONL."
    )
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DEFAULT)
    parser.add_argument("--target-root", type=Path, default=TARGET_ROOT_DEFAULT)
    parser.add_argument("--factor-dir", type=Path, default=FACTOR_DIR_DEFAULT)
    parser.add_argument("--actions-file", type=Path, default=SNAPSHOT)
    parser.add_argument(
        "--latest-factor-file", type=Path, default=LATEST_FACTOR_DEFAULT
    )
    parser.add_argument(
        "--metadata-file",
        type=Path,
        default=None,
        help="Optional code-keyed, date-stamped metadata snapshots JSON.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing year directory and retain it as a backup.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metadata_file = args.metadata_file
    if metadata_file is None:
        year = args.source_dir.name
        candidate = (
            args.target_root
            / year
            / "tushare_history"
            / f"metadata_snapshots_{year}.json"
        )
        if candidate.is_file():
            metadata_file = candidate
    try:
        stats = parse_source_data(
            source_dir=args.source_dir,
            target_root=args.target_root,
            factor_dir=args.factor_dir,
            latest_factor_file=args.latest_factor_file,
            metadata_file=metadata_file,
            overwrite=args.overwrite,
            actions_file=args.actions_file,
        )
    except Exception as error:
        print(f"ERROR: {error}", flush=True)
        return 1

    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
