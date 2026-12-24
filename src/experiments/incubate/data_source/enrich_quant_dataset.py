# -*- coding: utf-8 -*-
"""Add dated Tushare daily-basic and industry metadata to an existing year."""

import argparse
import json
import os
import sys
from pathlib import Path


DATA_ROOT = Path(r"D:\tool\dataset\source_data\quant_data")
DAILY_INFO_FIELDS = {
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


def load_metadata(path):
    with path.open("r", encoding="utf-8") as source:
        raw = json.load(source)
    result = {}
    for code, snapshots in raw.items():
        if isinstance(snapshots, dict):
            snapshots = [snapshots]
        result[code] = {item["as_of_date"]: item for item in snapshots}
    return result


def update_record(stock_code, stock, date_text, metadata):
    info = stock.get("i")
    if not isinstance(info, dict):
        raise ValueError("{} {}: i must be an object".format(date_text, stock_code))
    snapshot = metadata.get(stock_code, {}).get(date_text, {})
    info.pop("xt_bk", None)
    sector_list = list(snapshot.get("sector_list", []) or [])
    industry_name = str(snapshot.get("industry_name") or "")
    if not industry_name:
        for sector in sector_list:
            if isinstance(sector, str) and sector.startswith("SW1"):
                industry_name = sector[3:]
                break

    if snapshot.get("name"):
        info["name"] = snapshot["name"]
    else:
        info.setdefault("name", "")
    info["daily_basic_available"] = bool(
        snapshot.get("has_daily_basic", bool(snapshot))
    )
    info["metadata_as_of_date"] = date_text if snapshot else ""
    info["name_as_of_date"] = date_text if snapshot.get("name") else ""
    info["industry_as_of_date"] = date_text if industry_name else ""
    info["name_source"] = "tushare.namechange" if snapshot.get("name") else ""
    info["industry_source"] = "tushare.sw2021_l1" if industry_name else ""
    info["sector_list_as_of_date"] = date_text if sector_list else ""
    info["sector_list_source"] = "tushare.sw2021_l1" if sector_list else ""
    for field, default in DAILY_INFO_FIELDS.items():
        info[field] = snapshot.get(field, default)
    info["industry_name"] = industry_name
    info["sector_list"] = sector_list
    info["schema_version"] = 5
    if industry_name:
        info["metadata_source"] = "tushare.daily_basic+SW2021"
    else:
        info["metadata_source"] = "tushare.daily_basic"
    stock["name"] = info["name"]
    stock["code"] = stock_code
    return not bool(snapshot.get("has_daily_basic", snapshot))


def enrich_year(year):
    year_text = str(year)
    year_dir = DATA_ROOT / year_text
    history_dir = year_dir / "tushare_history"
    metadata_path = history_dir / ("metadata_snapshots_{}.json".format(year_text))
    if not year_dir.is_dir() or not metadata_path.is_file():
        raise FileNotFoundError("Parsed year or dated metadata is missing for {}".format(year_text))
    metadata = load_metadata(metadata_path)
    daily_files = sorted(year_dir.glob("hs_quant_base_*.json"))
    if not daily_files:
        raise FileNotFoundError("No daily JSONL files found for {}".format(year_text))

    stats = {"year": year, "daily_files": 0, "stock_days": 0,
             "stock_days_without_daily_basic": 0, "stock_days_with_sector_list": 0}
    backup_dir = DATA_ROOT / ".schema_v2_backup" / year_text
    backup_dir.mkdir(parents=True, exist_ok=True)
    for file_index, path in enumerate(daily_files, 1):
        date_text = path.stem[-8:]
        temp_path = path.with_name(path.name + ".tmp")
        backup_path = backup_dir / path.name
        if not backup_path.exists():
            os.link(path, backup_path)
        if temp_path.exists():
            raise FileExistsError("Temporary output already exists: {}".format(temp_path))
        try:
            with path.open("r", encoding="utf-8") as source, temp_path.open(
                "w", encoding="utf-8", newline="\n"
            ) as target:
                for line_number, line in enumerate(source, 1):
                    record = json.loads(line)
                    if not isinstance(record, dict) or len(record) != 1:
                        raise ValueError("{}:{}: invalid JSONL row".format(path.name, line_number))
                    code, stock = next(iter(record.items()))
                    missing_snapshot = update_record(code, stock, date_text, metadata)
                    if missing_snapshot:
                        stats["stock_days_without_daily_basic"] += 1
                    if stock["i"]["sector_list"]:
                        stats["stock_days_with_sector_list"] += 1
                    target.write(
                        json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                        + "\n"
                    )
                    stats["stock_days"] += 1
                target.flush()
                os.fsync(target.fileno())
            os.replace(temp_path, path)
            stats["daily_files"] += 1
            if file_index % 25 == 0 or file_index == len(daily_files):
                print("{} enriched {}/{} daily files".format(year_text, file_index, len(daily_files)), flush=True)
        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise

    stats["schema_version"] = 5
    manifest_path = history_dir / ("enrichment_manifest_{}.json".format(year_text))
    manifest_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True)
    args = parser.parse_args()
    if args.year < 1990 or args.year > 2099:
        raise ValueError("year must be between 1990 and 2099")
    print(json.dumps(enrich_year(args.year), ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print("ERROR: {}".format(error), file=sys.stderr, flush=True)
        sys.exit(1)
