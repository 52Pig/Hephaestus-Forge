"""Download resumable daily-bar supplements for historical KPL members."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd


FIELDS = (
    "date,code,open,high,low,close,volume,amount,adjustflag,turn,"
    "tradestatus,pctChg"
)


class UnsupportedMarketCode(ValueError):
    """Baostock does not expose the requested market/code format."""


def market_code(code: str) -> str:
    code = str(code).split(".")[0].strip().zfill(6)
    if code.startswith("801"):
        raise ValueError(f"sector/index code is not an individual stock: {code}")
    if code.startswith(("4", "8", "92")) or (code.startswith("9") and
                                                  not code.startswith("900")):
        raise UnsupportedMarketCode(f"Baostock does not support Beijing code: {code}")
    if code.startswith("900"):
        return "sh." + code
    if code.startswith("6"):
        return "sh." + code
    if code.startswith(("0", "2", "3")):
        return "sz." + code
    raise ValueError(f"unsupported mainland stock code: {code}")


def collect_member_codes(member_dir: Path) -> list[str]:
    codes = set()
    for path in sorted((member_dir / "days").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload.get("members", []):
            if not isinstance(row, list) or not row:
                continue
            code = str(row[0]).split(".")[0].strip().zfill(6)
            if code.isdigit() and not code.startswith("801"):
                codes.add(code)
    return sorted(codes)


def query_one(bs, code: str, start: str, end: str, adjustment: str):
    result = bs.query_history_k_data_plus(
        market_code(code), FIELDS, start_date=start, end_date=end,
        frequency="d", adjustflag=adjustment)
    if result.error_code != "0":
        raise RuntimeError(f"Baostock {result.error_code}: {result.error_msg}")
    rows = []
    while result.next():
        rows.append(result.get_row_data())
    return rows


def _write_csv_atomic(path: Path, rows: list[list[str]]) -> None:
    columns = FIELDS.split(",")
    frame = pd.DataFrame(rows, columns=columns)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def run(args):
    import baostock as bs

    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    bars_dir = output / "bars"
    bars_dir.mkdir(exist_ok=True)
    manifest_path = output / "manifest.csv"
    if manifest_path.exists():
        old = pd.read_csv(manifest_path, dtype={"code": str})
        rows = {str(row.code): row._asdict()
                for row in old.itertuples(index=False)}
    else:
        rows = {}
    codes = collect_member_codes(args.members)
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"Baostock login failed: {login.error_msg}")
    try:
        for position, code in enumerate(codes, 1):
            target = bars_dir / f"{code}.csv"
            previous = rows.get(code, {})
            adjustment = str(args.adjustment)
            if previous.get("status") in {"no_data", "unsupported"}:
                continue
            if (previous.get("status") == "ok" and
                    str(previous.get("adjustment", "")) == adjustment and target.exists()):
                continue
            try:
                market_code(code)
                for attempt in range(args.retries):
                    try:
                        data = query_one(bs, code, args.start, args.end, adjustment)
                        break
                    except Exception as exc:
                        if "10001001" in str(exc) or "not logged in" in str(exc).lower():
                            login = bs.login()
                            if login.error_code != "0":
                                raise RuntimeError(
                                    f"Baostock session refresh failed: {login.error_msg}") from exc
                            continue
                        if attempt + 1 >= args.retries:
                            raise
                        time.sleep(min(2 ** attempt, 12) * 0.5)
                _write_csv_atomic(target, data)
                rows[code] = {
                    "code": code, "status": "ok" if data else "no_data",
                    "row_count": len(data), "adjustment": adjustment, "error": "",
                }
            except UnsupportedMarketCode as exc:
                rows[code] = {
                    "code": code, "status": "unsupported", "row_count": 0,
                    "adjustment": adjustment, "error": str(exc),
                }
            except Exception as exc:
                rows[code] = {
                    "code": code, "status": "error", "row_count": 0,
                    "adjustment": adjustment,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            pd.DataFrame(rows.values()).sort_values("code").to_csv(
                manifest_path, index=False, encoding="utf-8-sig")
            if position % args.progress_every == 0 or position == len(codes):
                manifest = pd.DataFrame(rows.values())
                print(f"{position}/{len(codes)} stocks; "
                      f"ok={(manifest.status == 'ok').sum()}, "
                      f"no_data={(manifest.status == 'no_data').sum()}, "
                      f"errors={(manifest.status == 'error').sum()}", flush=True)
            if args.delay_seconds > 0:
                time.sleep(args.delay_seconds)
    finally:
        bs.logout()

    manifest = pd.DataFrame(rows.values()).sort_values("code")
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    summary = {
        "member_dir": str(args.members.resolve()),
        "requested_start": args.start, "requested_end": args.end,
        "adjustment": args.adjustment,
        "candidate_codes": len(codes),
        "downloaded_codes": int((manifest.status == "ok").sum()),
        "no_data_codes": int((manifest.status == "no_data").sum()),
        "unsupported_codes": int((manifest.status == "unsupported").sum()),
        "error_codes": int((manifest.status == "error").sum()),
        "rows": int(manifest.row_count.sum()),
        "manifest": str(manifest_path.resolve()),
    }
    (output / "download_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--members", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", default="2025-05-19")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--delay-seconds", type=float, default=0.02)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--adjustment", choices=("1", "2", "3"), default="2",
                        help="Baostock adjustment mode; 2 matches the local forward-adjusted CSV series")
    parser.add_argument("--progress-every", type=int, default=100)
    run(parser.parse_args())
