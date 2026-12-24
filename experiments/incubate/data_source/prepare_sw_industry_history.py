# -*- coding: utf-8 -*-
"""Download point-in-time Shenwan L1 industry memberships."""

import json
import os
import sys
import time
import urllib.request
from pathlib import Path


DATA_ROOT = Path(r"D:\tool\dataset\source_data\quant_data")
SHARED_DIR = DATA_ROOT / "shared"
CLASSIFY_PATH = SHARED_DIR / "sw2021_l1_classification.json"
MEMBER_DIR = SHARED_DIR / "sw2021_l1_members"
HISTORY_PATH = SHARED_DIR / "sw2021_l1_membership_history.json"
API_URL = "https://tl.kaixin8.top/tushare/sdk"
PAGE_SIZE = 5000


def call_api(api_name, params, fields, token, attempts=3):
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
            with urllib.request.urlopen(request, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))
            if result.get("code") == 0 and isinstance(result.get("data"), dict):
                return result
            message = "{} {}".format(result.get("code"), result.get("msg"))
        except Exception as error:
            message = "{}: {}".format(type(error).__name__, error)
        if attempt + 1 < attempts:
            delay = 30 if "upstream_pool_exhausted" in message else 2 ** attempt
            print("API retry {}/{} after {}s: {}".format(attempt + 1, attempts, delay, message), flush=True)
            time.sleep(delay)
    raise RuntimeError("{} failed after {} attempts: {}".format(api_name, attempts, message))


def read_or_download_classification(token):
    if CLASSIFY_PATH.exists():
        return json.loads(CLASSIFY_PATH.read_text(encoding="utf-8"))
    result = call_api(
        "index_classify",
        {"src": "SW2021", "level": "L1"},
        "index_code,industry_name,level,parent_code,src",
        token,
    )
    data = result["data"]
    fields = data["fields"]
    items = data["items"]
    if not items or result.get("count", len(items)) != len(items):
        raise RuntimeError("Invalid SW2021 L1 industry classification response")
    payload = {"fields": fields, "items": items, "count": len(items)}
    CLASSIFY_PATH.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def download_members(index_code, industry_name, token):
    member_path = MEMBER_DIR / (index_code + ".json")
    if member_path.exists():
        return json.loads(member_path.read_text(encoding="utf-8"))
    rows = []
    fields = None
    for page_index in range(100):
        page_path = MEMBER_DIR / ("{}_page_{:03d}.json".format(index_code, page_index))
        if page_path.exists():
            page = json.loads(page_path.read_text(encoding="utf-8"))
        else:
            result = call_api(
                "index_member",
                {"index_code": index_code, "limit": PAGE_SIZE,
                 "offset": page_index * PAGE_SIZE},
                "index_code,con_code,in_date,out_date,is_new",
                token,
            )
            data = result["data"]
            page_rows = data.get("items", [])
            if len(page_rows) > PAGE_SIZE:
                raise RuntimeError("Index membership page exceeds requested limit")
            page = {"fields": data["fields"], "items": page_rows, "count": len(page_rows)}
            page_path.write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8")
        page_rows = page.get("items")
        if not isinstance(page_rows, list) or page.get("count") != len(page_rows):
            raise RuntimeError("Invalid saved membership response: {}".format(page_path))
        fields = page["fields"]
        rows.extend(page_rows)
        if len(page_rows) < PAGE_SIZE:
            break
        time.sleep(0.15)
    else:
        raise RuntimeError("Membership pagination exceeded safety limit for {}".format(index_code))
    payload = {"industry_name": industry_name, "fields": fields, "items": rows}
    member_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def main():
    token = os.environ.get("TUSHARE_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Set TUSHARE_TOKEN in the environment before running")
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    MEMBER_DIR.mkdir(parents=True, exist_ok=True)
    classification = read_or_download_classification(token)
    fields = classification["fields"]
    index_code_index = fields.index("index_code")
    industry_name_index = fields.index("industry_name")
    histories = {}
    industries = classification["items"]
    for index, industry in enumerate(industries, 1):
        index_code = industry[index_code_index]
        industry_name = industry[industry_name_index]
        payload = download_members(index_code, industry_name, token)
        member_fields = payload["fields"]
        positions = {field: member_fields.index(field) for field in member_fields}
        for row in payload["items"]:
            start = row[positions["in_date"]]
            if not start:
                continue
            code = row[positions["con_code"]]
            histories.setdefault(code, []).append(
                {
                    "in_date": start,
                    "out_date": row[positions["out_date"]] or "",
                    "industry_name": industry_name,
                }
            )
        print("Downloaded industry {}/{} {}".format(index, len(industries), index_code), flush=True)
    for rows in histories.values():
        rows.sort(key=lambda item: (item["in_date"], item["industry_name"]))
    HISTORY_PATH.write_text(
        json.dumps(histories, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    print(json.dumps({"industry_codes": len(industries), "stock_codes": len(histories),
                      "history_file": str(HISTORY_PATH)}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print("ERROR: {}".format(error), file=sys.stderr, flush=True)
        sys.exit(1)
