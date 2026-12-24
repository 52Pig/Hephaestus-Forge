# -*- coding: utf-8 -*-
"""Add dated-sector provenance fields without recomputing existing features."""

import argparse
import json
import os
import sys
import time
from pathlib import Path


DATA_ROOT = Path(r"D:\tool\dataset\source_data\quant_data")


def update_year(year):
    year_text = str(year)
    year_dir = DATA_ROOT / year_text
    paths = sorted(year_dir.glob("hs_quant_base_*.json"))
    if not paths:
        raise FileNotFoundError("No daily files for {}".format(year_text))
    started = time.monotonic()
    stats = {"year": year, "daily_files": 0, "stock_days": 0, "schema_version": 6}
    for index, path in enumerate(paths, 1):
        trade_date = path.stem[-8:]
        temp_path = path.with_name(path.name + ".sector.tmp")
        if temp_path.exists():
            raise FileExistsError(str(temp_path))
        try:
            with path.open("rb") as source, temp_path.open(
                "wb"
            ) as target:
                for line_number, line in enumerate(source, 1):
                    if time.monotonic() - started > 7200:
                        raise TimeoutError("sector provenance backfill exceeded two hours")
                    info_marker = line.find(b'"i":')
                    if info_marker < 0:
                        raise ValueError("{}:{} missing i".format(path.name, line_number))
                    info_start = info_marker + len(b'"i":')
                    data_marker = line.find(b',"d":', info_start)
                    if data_marker < 0:
                        raise ValueError("{}:{} missing d".format(path.name, line_number))
                    info = json.loads(line[info_start:data_marker].decode("utf-8"))
                    if not isinstance(info, dict):
                        raise ValueError("{}:{} invalid i".format(path.name, line_number))
                    industry_name = str(info.get("industry_name") or "")
                    industry_date = str(info.get("industry_as_of_date") or "")
                    if industry_name and industry_date == trade_date:
                        info["sector_list"] = ["SW1" + industry_name]
                        info["sector_list_as_of_date"] = trade_date
                        info["sector_list_source"] = "tushare.sw2021_l1_point_in_time"
                        info["industry_level1"] = industry_name
                    else:
                        info["sector_list"] = []
                        info["sector_list_as_of_date"] = ""
                        info["sector_list_source"] = ""
                        info["industry_level1"] = ""
                    info["industry_level2"] = ""
                    info["industry_level3"] = ""
                    info["csrc_industry_level1"] = ""
                    info["csrc_industry_level2"] = ""
                    info["sector_count"] = len(info["sector_list"])
                    info["schema_version"] = 6
                    encoded_info = json.dumps(
                        info, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                    ).encode("utf-8")
                    target.write(line[:info_start] + encoded_info + line[data_marker:])
                    stats["stock_days"] += 1
                target.flush()
                os.fsync(target.fileno())
            os.replace(temp_path, path)
            stats["daily_files"] += 1
            if index % 25 == 0 or index == len(paths):
                print(
                    "{} sector provenance {}/{}".format(year_text, index, len(paths)),
                    flush=True,
                )
        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(update_year(args.year), ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print("ERROR: {}".format(error), file=sys.stderr, flush=True)
        sys.exit(1)
