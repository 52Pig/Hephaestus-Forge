"""Download historical daily KPL sector-strength snapshots with resume support."""
from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests


API_URL = "https://apphis.longhuvip.com/w1/api/index.php"
USER_AGENT = (
    "Dalvik/2.1.0 (Linux; U; Android 7.1.2; SM-G9810 Build/QP1A.190711.020)"
)


class NoDataDay(RuntimeError):
    """The API rejects a date as a non-session / unavailable historical day."""

    def __init__(self, message: str, calls: int):
        super().__init__(message)
        self.calls = calls


def fetch_day(session: requests.Session, day: str, page_size: int = 60,
              retries: int = 5, delay_seconds: float = 0.15,
              max_pages: int = 30) -> tuple[list, int]:
    """Fetch every page for one date, validating response date and pagination."""
    records = []
    calls = 0
    for page in range(max_pages):
        index = page * page_size
        body = {
            "Order": 1, "a": "RealRankingInfo", "c": "ZhiShuRanking",
            "st": page_size, "Date": day, "Index": index,
            "PhoneOSNew": 1, "apiv": "w40", "Type": 1, "ZSType": 7,
        }
        response = None
        for attempt in range(retries):
            try:
                calls += 1
                response = session.post(
                    API_URL, data=body, headers={"User-Agent": USER_AGENT},
                    timeout=25)
                response.raise_for_status()
                payload = response.json()
                if str(payload.get("errcode", "0")) != "0":
                    if str(payload.get("errcode")) == "1020":
                        raise NoDataDay(
                            f"API has no snapshot for {day} (errcode 1020)", calls)
                    raise RuntimeError(
                        f"API error {payload.get('errcode')}: {payload.get('errmsg', '')}")
                response_days = payload.get("Day") or []
                if response_days and str(response_days[0]) != day:
                    raise RuntimeError(
                        f"API date mismatch: requested {day}, got {response_days[0]}")
                page_rows = payload.get("list") or []
                if not isinstance(page_rows, list):
                    raise RuntimeError("API list field is not a list")
                records.extend(page_rows)
                if len(page_rows) < page_size:
                    return records, calls
                time.sleep(delay_seconds + random.uniform(0.0, delay_seconds))
                break
            except NoDataDay:
                raise
            except Exception:
                if attempt + 1 >= retries:
                    raise
                time.sleep(min(2 ** attempt, 12) + random.uniform(0.0, 0.5))
        if response is None:
            raise RuntimeError(f"no response for {day}, page {page}")
    raise RuntimeError(f"pagination exceeded {max_pages} pages for {day}")


def _write_json_atomic(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _summarize_day_files(day_dir: Path) -> tuple[int, int]:
    """Return unique theme codes across files and total theme-day records."""
    codes = set()
    record_count = 0
    for path in day_dir.glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload.get("records", [])
        record_count += len(records)
        codes.update(str(record[0]) for record in records
                     if isinstance(record, list) and record)
    return len(codes), record_count


def run(args) -> dict:
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    day_dir = output / "days"
    day_dir.mkdir(exist_ok=True)

    calendar = pd.read_csv(args.calendar, usecols=["date"], dtype={"date": str})
    calendar["date"] = calendar["date"].str.replace("-", "", regex=False).str.zfill(8)
    start_key = args.start.replace("-", "")
    end_key = args.end.replace("-", "")
    dates = sorted(set(calendar.loc[
        calendar["date"].between(start_key, end_key), "date"].tolist()))
    if getattr(args, "include_weekdays", False):
        weekday_dates = pd.bdate_range(
            start=pd.to_datetime(start_key), end=pd.to_datetime(end_key)
        ).strftime("%Y%m%d")
        dates = sorted(set(dates).union(weekday_dates))
    if not dates:
        raise ValueError("no trading dates found in the requested range")

    manifest_path = output / "manifest.csv"
    if manifest_path.exists():
        old = pd.read_csv(manifest_path, dtype={"date": str})
        rows = {str(row.date): row._asdict() for row in old.itertuples(index=False)}
    else:
        rows = {}

    session = requests.Session()
    for position, day_key in enumerate(dates, 1):
        day = f"{day_key[:4]}-{day_key[4:6]}-{day_key[6:8]}"
        target = day_dir / f"{day_key}.json"
        previous = rows.get(day_key, {})
        if previous.get("status") in {"ok", "no_data"} and \
                (previous.get("status") == "no_data" or target.exists()):
            continue
        try:
            records, calls = fetch_day(
                session, day, page_size=args.page_size,
                retries=args.retries, delay_seconds=args.delay_seconds,
                max_pages=args.max_pages)
            # Remove duplicate codes without changing the API's rank order.
            seen, unique = set(), []
            for record in records:
                if not isinstance(record, list) or len(record) < 2:
                    raise RuntimeError(f"malformed theme row for {day}")
                key = str(record[0])
                if key not in seen:
                    seen.add(key)
                    unique.append(record)
            _write_json_atomic(target, {
                "requested_date": day, "source": "longhu historical sector-strength API",
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "page_size": args.page_size, "request_count": calls,
                "record_count": len(unique), "records": unique,
            })
            rows[day_key] = {"date": day_key, "status": "ok" if unique else "no_data",
                             "record_count": len(unique), "request_count": calls,
                             "error": ""}
        except NoDataDay as exc:
            rows[day_key] = {"date": day_key, "status": "no_data",
                             "record_count": 0, "request_count": exc.calls,
                             "error": ""}
        except Exception as exc:
            rows[day_key] = {"date": day_key, "status": "error",
                             "record_count": 0, "request_count": 0,
                             "error": f"{type(exc).__name__}: {exc}"}

        manifest = pd.DataFrame(rows.values()).sort_values("date")
        manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
        if position % args.progress_every == 0 or position == len(dates):
            ok = int((manifest["status"] == "ok").sum())
            no_data = int((manifest["status"] == "no_data").sum())
            errors = int((manifest["status"] == "error").sum())
            print(f"{position}/{len(dates)} dates; ok={ok}, no_data={no_data}, errors={errors}",
                  flush=True)
        time.sleep(args.date_delay_seconds)

    manifest = pd.DataFrame(rows.values()).sort_values("date")
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    unique_theme_codes, theme_day_records = _summarize_day_files(day_dir)
    result = {
        "requested_start": args.start, "requested_end": args.end,
        "calendar_days": len(dates),
        "downloaded_days": int((manifest["status"] == "ok").sum()),
        "no_data_days": int((manifest["status"] == "no_data").sum()),
        "error_days": int((manifest["status"] == "error").sum()),
        "unique_theme_codes": unique_theme_codes,
        "theme_day_records": theme_day_records,
        "manifest": str(manifest_path.resolve()),
    }
    (output / "download_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--calendar", type=Path,
                        default=Path(r"D:\tool\dataset\csv_data\000001.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/outputs/kpl_historical_heat_20240328_20251231"))
    parser.add_argument("--start", default="2024-03-28")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--page-size", type=int, default=60)
    parser.add_argument("--max-pages", type=int, default=30)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--delay-seconds", type=float, default=0.15)
    parser.add_argument("--date-delay-seconds", type=float, default=0.2)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--include-weekdays", action="store_true",
                        help="also query weekdays missing from the supplied calendar; exchange holidays are recorded as no_data")
    run(parser.parse_args())
