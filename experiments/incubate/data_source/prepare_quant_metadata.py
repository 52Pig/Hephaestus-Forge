# -*- coding: utf-8 -*-
"""Download dated Tushare fundamentals and prepare metadata for a year."""

import argparse
import calendar as calendar_module
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request
from pathlib import Path


DATA_ROOT = Path(r"D:\tool\dataset\source_data\quant_data")
SOURCE_ROOT = Path(r"D:\BaiduNetdiskDownload")
NAME_HISTORY = DATA_ROOT / "2005" / "tushare_history" / "namechange_history_1990_20261126.json"
API_URL = "http://tl.kaixin8.top/tushare/sdk"
FIELDS = (
    "ts_code,trade_date,close,turnover_rate,turnover_rate_f,volume_ratio,"
    "pe,pe_ttm,pb,ps,ps_ttm,dv_ratio,dv_ttm,total_share,float_share,"
    "free_share,total_mv,circ_mv"
)
FIELD_GROUPS = (
    "ts_code,trade_date,close,turnover_rate,turnover_rate_f,volume_ratio,total_mv",
    "ts_code,trade_date,circ_mv,pe,pe_ttm,pb,ps,ps_ttm",
    "ts_code,trade_date,dv_ratio,dv_ttm,total_share,float_share,free_share",
)
INDUSTRY_HISTORY = DATA_ROOT / "shared" / "sw2021_l1_membership_history.json"


def call_api(api_name, params, fields, token, attempts=5):
    request_data = json.dumps(
        {"api_name": api_name, "token": token, "params": params, "fields": fields}
    ).encode("utf-8")
    for attempt in range(attempts):
        request = urllib.request.Request(
            API_URL,
            data=request_data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.loads(response.read().decode("utf-8"))
            if result.get("code") == 0 and isinstance(result.get("data"), dict):
                return result
            message = "{} {}".format(result.get("code"), result.get("msg"))
        except Exception as error:
            message = "{}: {}".format(type(error).__name__, error)
        if attempt + 1 < attempts:
            delay = 30 if "upstream_pool_exhausted" in message else min(30, 5 * (attempt + 1))
            print("API retry {}/{} after {}s: {}".format(attempt + 1, attempts, delay, message), flush=True)
            time.sleep(delay)
    raise RuntimeError("{} failed after {} attempts: {}".format(api_name, attempts, message))


def read_name_history():
    with NAME_HISTORY.open("r", encoding="utf-8") as source:
        raw = json.load(source)
    fields = raw["fields"]
    positions = {field: fields.index(field) for field in fields}
    by_code = {}
    for row in raw["items"]:
        code = row[positions["ts_code"]]
        start = row[positions["start_date"]]
        end = row[positions["end_date"]]
        by_code.setdefault(code, []).append((start, end or "99999999", row[positions["name"]] or ""))
    for rows in by_code.values():
        rows.sort()
    return by_code


def name_on_date(rows, date_text):
    for start, end, name in rows:
        if start <= date_text <= end:
            return name
    return ""


def load_industry_history():
    if not INDUSTRY_HISTORY.is_file():
        return {}
    with INDUSTRY_HISTORY.open("r", encoding="utf-8") as source:
        return json.load(source)


def calendar_from_source(source_dir, source_stocks):
    """Recover the trading dates from a full-year source stock CSV."""
    for stock_code in source_stocks or []:
        path = source_dir / (stock_code + ".csv")
        if not path.is_file():
            continue
        dates = set()
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not reader.fieldnames or "trade_time" not in reader.fieldnames:
                continue
            for row in reader:
                value = str(row.get("trade_time") or "")[:10].replace("-", "")
                if len(value) == 8 and value.isdigit() and value.startswith(source_dir.name):
                    dates.add(value)
        if dates:
            ordered_dates = sorted(dates)
            return {
                "fields": ["cal_date", "is_open"],
                "items": [[date_text, 1] for date_text in ordered_dates],
                "source": "minute_csv_dates:{}".format(path.name),
            }
    raise RuntimeError("could not recover a trading calendar from source minute CSVs")


def industry_on_date(rows, date_text):
    for item in rows:
        if item["in_date"] <= date_text and (
            not item["out_date"] or date_text <= item["out_date"]
        ):
            name = item["industry_name"]
            return name, ["SW1" + name] if name else []
    return "", []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True, help="Calendar year to prepare")
    args = parser.parse_args()
    if args.year < 1990 or args.year > 2099:
        raise ValueError("year must be between 1990 and 2099")
    year = str(args.year)
    source_dir = SOURCE_ROOT / year
    history_dir = DATA_ROOT / year / "tushare_history"
    token = os.environ.get("TUSHARE_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Set TUSHARE_TOKEN in the environment before running")
    if not NAME_HISTORY.is_file():
        raise FileNotFoundError("Historical name data is missing")
    source_stocks = None
    if source_dir.is_dir():
        source_stocks = sorted(path.stem for path in source_dir.glob("*.csv"))
        if not source_stocks:
            raise FileNotFoundError("No source CSV files found in {}".format(source_dir))
    elif not (DATA_ROOT / year).is_dir():
        raise FileNotFoundError("Neither source CSVs nor existing parsed output exist for {}".format(year))
    history_dir.mkdir(parents=True, exist_ok=True)

    calendar_path = history_dir / ("trading_calendar_{}.json".format(year))
    if calendar_path.exists():
        calendar = json.loads(calendar_path.read_text(encoding="utf-8"))
        if "fields" not in calendar:
            if isinstance(calendar.get("data"), dict):
                calendar = calendar["data"]
            elif isinstance(calendar.get("response"), dict):
                calendar = calendar["response"].get("data", {})
    else:
        try:
            result = call_api(
                "trade_cal",
                {"exchange": "SSE", "start_date": year + "0101", "end_date": year + "1231"},
                "exchange,cal_date,is_open,pretrade_date",
                token,
            )
            calendar = result["data"]
            calendar["source"] = "tushare.trade_cal"
        except Exception as error:
            if source_dir.is_dir() and source_stocks:
                print(
                    "{} trade_cal unavailable, recovering dates from source CSV: {}".format(
                        year, error
                    ),
                    flush=True,
                )
                calendar = calendar_from_source(source_dir, source_stocks)
            else:
                raise
        calendar_path.write_text(json.dumps(calendar, ensure_ascii=False), encoding="utf-8")
    if not isinstance(calendar, dict) or not {"fields", "items"}.issubset(calendar):
        raise RuntimeError("Invalid saved trading calendar: {}".format(calendar_path))
    calendar_fields = calendar["fields"]
    date_index = calendar_fields.index("cal_date")
    open_index = calendar_fields.index("is_open")
    dates = sorted(
        row[date_index]
        for row in calendar["items"]
        if int(row[open_index]) == 1 and row[date_index].startswith(year)
    )
    if not dates:
        raise RuntimeError("No trading dates returned for {}".format(year))

    daily_dir = history_dir / "daily_basic_by_date"
    daily_dir.mkdir(exist_ok=True)
    page_dir = history_dir / "daily_basic_pages"
    page_dir.mkdir(exist_ok=True)
    all_rows = []
    unavailable_dates = []
    page_size = 5000
    months = sorted({date_text[:6] for date_text in dates})

    def fetch_pages(params, cache_prefix, fields, attempts=5):
        rows_for_query = []
        page_index = 0
        while page_index < 100:
            page_path = page_dir / ("{}_page_{:03d}.json".format(cache_prefix, page_index))
            if page_path.exists():
                page = json.loads(page_path.read_text(encoding="utf-8"))
                if not set(fields.split(",")).issubset(set(page.get("fields", []))):
                    page = None
            else:
                page = None
            if page is None:
                request_params = dict(params)
                request_params.update({"limit": page_size, "offset": page_index * page_size})
                result = call_api(
                    "daily_basic",
                    request_params,
                    fields,
                    token,
                    attempts=attempts,
                )
                data = result["data"]
                page_rows = data.get("items", [])
                if len(page_rows) > page_size:
                    raise RuntimeError("daily_basic page exceeds the requested limit")
                page = {
                    "fields": data["fields"],
                    "items": page_rows,
                    "count": len(page_rows),
                    "request_id": result.get("request_id"),
                }
                temporary_path = page_path.with_suffix(page_path.suffix + ".tmp")
                temporary_path.write_text(
                    json.dumps(page, ensure_ascii=False), encoding="utf-8"
                )
                os.replace(temporary_path, page_path)
            page_rows = page.get("items")
            if (
                not isinstance(page_rows, list)
                or page.get("count") != len(page_rows)
                or len(page_rows) > page_size
            ):
                raise RuntimeError("Invalid saved daily_basic page: {}".format(page_path))
            rows_for_query.extend((page["fields"], row) for row in page_rows)
            print(
                "{} verified {} page {} with {} rows".format(
                    year, cache_prefix, page_index + 1, len(page_rows)
                ),
                flush=True,
            )
            page_index += 1
            if len(page_rows) < page_size:
                return rows_for_query
            time.sleep(0.2)
        raise RuntimeError(
            "daily_basic pagination exceeded the 100-page safety limit for {}".format(
                cache_prefix
            )
        )

    if args.year == 2014:
        date_chunks = [dates[index : index + 2] for index in range(0, len(dates), 2)]
    else:
        dates_by_month = {}
        for date_text in dates:
            dates_by_month.setdefault(date_text[:6], []).append(date_text)
        date_chunks = [dates_by_month[month] for month in months]
    full_fields = FIELDS.split(",")
    with ThreadPoolExecutor(max_workers=1) as executor:
        for date_chunk in date_chunks:
            start_date = date_chunk[0]
            end_date = date_chunk[-1]
            prefix = (
                start_date
                if start_date == end_date
                else start_date + "_" + end_date
            )
            params = {"start_date": start_date, "end_date": end_date}
            requests = {
                executor.submit(
                    fetch_pages,
                    params,
                    prefix + "_g{}".format(group_index + 1),
                    group_fields,
                    2,
                ): (group_index, group_fields)
                for group_index, group_fields in enumerate(FIELD_GROUPS)
            }
            rows_by_key = {}
            successful_groups = 0
            for future in as_completed(requests):
                group_index, group_fields = requests[future]
                try:
                    group_rows = future.result()
                except Exception as group_error:
                    unavailable_dates.extend(date_chunk)
                    print(
                        "{} {} daily_basic group {} unavailable: {}".format(
                            year, prefix, group_index + 1, group_error
                        ),
                        flush=True,
                    )
                    continue
                successful_groups += 1
                for returned_fields, row in group_rows:
                    positions = {
                        field: returned_fields.index(field)
                        for field in returned_fields
                    }
                    date_text = str(row[positions["trade_date"]])
                    code = str(row[positions["ts_code"]])
                    item = rows_by_key.setdefault(
                        (date_text, code),
                        {"ts_code": code, "trade_date": date_text},
                    )
                    for field in group_fields.split(","):
                        if field not in {"ts_code", "trade_date"}:
                            item[field] = row[positions[field]]

            for item in rows_by_key.values():
                all_rows.append(
                    (
                        full_fields,
                        [item.get(field, "") for field in full_fields],
                    )
                )
            print(
                "{} verified {} daily_basic groups {}/{} with {} stock-days".format(
                    year,
                    prefix,
                    successful_groups,
                    len(FIELD_GROUPS),
                    len(rows_by_key),
                ),
                flush=True,
            )
            if successful_groups != len(FIELD_GROUPS):
                raise RuntimeError(
                    "daily_basic groups incomplete for {}: {}/{}".format(
                        prefix, successful_groups, len(FIELD_GROUPS)
                    )
                )

    if not all_rows:
        raise RuntimeError("daily_basic returned no rows for {}".format(year))
    rows_by_date = {date_text: [] for date_text in dates}
    seen = set()
    for fields, row in all_rows:
        positions = {field: fields.index(field) for field in fields}
        date_text = row[positions["trade_date"]]
        code = row[positions["ts_code"]]
        if date_text not in rows_by_date:
            raise RuntimeError("daily_basic returned an out-of-year date: {}".format(date_text))
        key = (date_text, code)
        if key in seen:
            raise RuntimeError("duplicate daily_basic record: {} {}".format(*key))
        seen.add(key)
        rows_by_date[date_text].append(row)
    counts = {}
    for date_text, rows in rows_by_date.items():
        payload = {"fields": all_rows[0][0], "items": rows, "count": len(rows)}
        (daily_dir / (date_text + ".json")).write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        counts[date_text] = len(rows)
    extra_dates = {path.stem for path in daily_dir.glob("*.json")} - set(dates)
    for date_text in extra_dates:
        (daily_dir / (date_text + ".json")).unlink()

    name_history = read_name_history()
    industry_history = load_industry_history()
    metadata = {code: [] for code in source_stocks} if source_stocks is not None else {}
    matched_rows = 0
    missing_rows = 0
    for date_text in dates:
        payload = json.loads((daily_dir / (date_text + ".json")).read_text(encoding="utf-8"))
        fields = payload["fields"]
        positions = {field: fields.index(field) for field in fields}
        values_by_code = {}
        for row in payload["items"]:
            code = row[positions["ts_code"]]
            if source_stocks is None or code in metadata:
                values_by_code[code] = row
        if source_stocks is None:
            for code in values_by_code:
                metadata.setdefault(code, [])
        codes_for_date = source_stocks if source_stocks is not None else sorted(values_by_code)
        for code in codes_for_date:
            row = values_by_code.get(code)
            historical_name = name_on_date(name_history.get(code, []), date_text)
            industry_name, sector_list = industry_on_date(
                industry_history.get(code, []), date_text
            )
            if row is None:
                missing_rows += 1
                item = {
                    "as_of_date": date_text,
                    "has_daily_basic": False,
                    "name": historical_name,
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
                    "industry_name": industry_name,
                    "sector_list": sector_list,
                    "name_source": "tushare.namechange" if historical_name else "",
                    "industry_source": "tushare.sw2021_l1" if industry_name else "",
                    "sector_list_source": "tushare.sw2021_l1" if sector_list else "",
                    "schema_version": 6,
                    "metadata_source": "tushare.daily_basic+SW2021" if industry_name else "tushare.daily_basic",
                }
            else:
                matched_rows += 1
                item = {
                    "as_of_date": date_text,
                    "has_daily_basic": True,
                    "name": historical_name,
                    "daily_close": float(row[positions["close"]] or 0),
                    "total_mv": float(row[positions["total_mv"]] or 0) * 10000,
                    "circ_mv": float(row[positions["circ_mv"]] or 0) * 10000,
                    "total_share": float(row[positions["total_share"]] or 0) * 10000,
                    "float_share": float(row[positions["float_share"]] or 0) * 10000,
                    "free_share": float(row[positions["free_share"]] or 0) * 10000,
                    "turnover_pct": (float(row[positions["turnover_rate"]])
                                     if row[positions["turnover_rate"]] not in (None, "") else None),
                    "turnover_free_pct": float(row[positions["turnover_rate_f"]] or 0),
                    "volume_ratio": float(row[positions["volume_ratio"]] or 0),
                    "pe": float(row[positions["pe"]] or 0),
                    "pe_ttm": float(row[positions["pe_ttm"]] or 0),
                    "pb_mrq": float(row[positions["pb"]] or 0),
                    "ps": float(row[positions["ps"]] or 0),
                    "ps_ttm": float(row[positions["ps_ttm"]] or 0),
                    "dividend_yield_pct": float(row[positions["dv_ratio"]] or 0),
                    "dividend_yield_ttm_pct": float(row[positions["dv_ttm"]] or 0),
                    "industry_name": industry_name,
                    "sector_list": sector_list,
                    "name_source": "tushare.namechange" if historical_name else "",
                    "industry_source": "tushare.sw2021_l1" if industry_name else "",
                    "sector_list_source": "tushare.sw2021_l1" if sector_list else "",
                    "schema_version": 6,
                    "metadata_source": "tushare.daily_basic+SW2021" if industry_name else "tushare.daily_basic",
                }
            metadata[code].append(item)

    metadata_path = history_dir / ("metadata_snapshots_{}.json".format(year))
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    manifest = {
        "year": args.year,
        "trading_days": len(dates),
        "daily_basic_rows_by_date": counts,
        "source_stock_files": len(source_stocks) if source_stocks is not None else None,
        "daily_basic_unique_codes": len({code for _, code in seen}),
        "stock_days_with_daily_basic": matched_rows,
        "stock_days_missing_daily_basic": missing_rows,
        "daily_basic_unavailable_dates": unavailable_dates,
        "metadata_file": str(metadata_path),
        "name_source": str(NAME_HISTORY),
        "daily_basic_fields": FIELDS.split(","),
        "output_units": {
            "total_mv": "CNY",
            "circ_mv": "CNY",
            "total_share": "shares",
            "float_share": "shares",
            "free_share": "shares",
            "turnover_pct": "percent",
            "turnover_free_pct": "percent",
            "dividend_yield_pct": "percent",
            "dividend_yield_ttm_pct": "percent",
        },
        "missing_daily_basic_values": "zeroed for that exact date, never carried forward",
        "industry_source": "Tushare SW2021 L1 dated index membership when available",
        "sector_list_source": "dated SW2021 L1 membership",
        "schema_version": 6,
    }
    (history_dir / ("prepare_manifest_{}.json".format(year))).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print("ERROR: {}".format(error), file=sys.stderr, flush=True)
        sys.exit(1)
