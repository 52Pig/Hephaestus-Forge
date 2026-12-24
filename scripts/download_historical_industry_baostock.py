"""Download point-in-time industry classifications, one trading day per JSONL."""
from __future__ import annotations

import argparse
import json
import re
import socket
import time
from datetime import date
from pathlib import Path

import baostock as bs


def normalize_date(value: str) -> str:
    value = value.replace("-", "")
    if len(value) != 8 or not value.isdigit():
        raise ValueError(f"invalid date: {value}")
    return date(int(value[:4]), int(value[4:6]), int(value[6:])).isoformat()


def login() -> None:
    result = bs.login()
    if result.error_code != "0":
        raise RuntimeError(f"Baostock login failed: {result.error_msg}")


def fetch(requested_date: str) -> list[dict]:
    requested_date = normalize_date(requested_date)
    result = bs.query_stock_industry(date=requested_date)
    if result.error_code != "0":
        login()
        result = bs.query_stock_industry(date=requested_date)
    if result.error_code != "0":
        raise RuntimeError(f"{requested_date}: {result.error_msg}")

    rows = []
    while result.next():
        values = result.get_row_data()
        source_date = normalize_date(values[0])
        if source_date > requested_date:
            raise RuntimeError(
                f"future industry data: requested={requested_date}, source={source_date}"
            )
        code = values[1].split(".")[-1].zfill(6)
        if not re.fullmatch(r"\d{6}", code):
            raise RuntimeError(f"invalid stock code from Baostock: {values[1]!r}")
        rows.append({
            "asof_date": requested_date,
            "source_update_date": source_date,
            "code": code,
            "name": values[2],
            "industry": values[3],
            "industry_classification": values[4],
            "source": "baostock.query_stock_industry",
        })

    codes = [row["code"] for row in rows]
    if len(codes) != len(set(codes)):
        raise RuntimeError(f"duplicate stock codes for {requested_date}")
    return rows


def valid_existing(path: Path, requested_date: str) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if not rows:
            return False
        codes = set()
        for row in rows:
            if row.get("asof_date") != requested_date:
                return False
            source_date = normalize_date(str(row.get("source_update_date", "")))
            if source_date > requested_date:
                return False
            code = str(row.get("code", ""))
            if not re.fullmatch(r"\d{6}", code) or code in codes:
                return False
            codes.add(code)
        return True
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def append_error(output_dir: Path, requested_date: str, message: str) -> None:
    error_path = output_dir / "historical_industry_errors.jsonl"
    error_path.parent.mkdir(parents=True, exist_ok=True)
    with error_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"requested": requested_date, "error": message}, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dates", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("D:/tool/dataset/a_share_metadata"))
    parser.add_argument("--max-dates", type=int)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--socket-timeout", type=float, default=30.0,
                        help="maximum wait for a Baostock socket operation, in seconds")
    args = parser.parse_args()
    if args.socket_timeout <= 0:
        parser.error("--socket-timeout must be greater than zero")
    socket.setdefaulttimeout(args.socket_timeout)
    # Accept manifests produced by both Python and PowerShell (the latter may add a UTF-8 BOM).
    dates = json.loads(args.dates.read_text(encoding="utf-8-sig"))["dates"]
    login()
    completed = 0
    processed = 0
    try:
        for value in dates:
            requested_date = normalize_date(str(value))
            compact = requested_date.replace("-", "")
            target = args.output_dir / compact[:4] / f"metadata_{compact}.jsonl"
            if valid_existing(target, requested_date):
                continue
            if args.max_dates is not None and processed >= args.max_dates:
                break

            rows = []
            last_error = None
            for attempt in range(max(1, args.retries)):
                try:
                    rows = fetch(requested_date)
                    last_error = None
                    break
                except Exception as exc:
                    last_error = str(exc)
                    if attempt + 1 < max(1, args.retries):
                        time.sleep(2 * (attempt + 1))
                        try:
                            login()
                        except Exception as login_error:
                            last_error += f"; reconnect failed: {login_error}"
            processed += 1
            if not rows:
                append_error(args.output_dir, requested_date, last_error or "empty response")
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".tmp")
            with temporary.open("w", encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            temporary.replace(target)
            completed += 1
            print(json.dumps({"requested": requested_date, "rows": len(rows)}, ensure_ascii=False), flush=True)
        print(json.dumps({"processed": processed, "completed": completed}, ensure_ascii=False), flush=True)
    finally:
        bs.logout()


if __name__ == "__main__":
    main()
