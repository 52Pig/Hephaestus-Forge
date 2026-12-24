"""Download point-in-time constituent lists for OOS-selected KPL themes."""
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
USER_AGENT = "Dalvik/2.1.0 (Linux; U; Android 7.1.2; SM-G9810 Build/QP1A.190711.020)"


class NoDataDay(RuntimeError):
    pass


def _key(value) -> str:
    if pd.isna(value):
        return ""
    text_value = str(value).strip()
    if text_value.endswith(".0"):
        text_value = text_value[:-2]
    return text_value


def select_daily_themes(score_path: Path, horizon: int) -> pd.DataFrame:
    frame = pd.read_csv(score_path, dtype={"theme_code": str})
    required = {"date", "theme_code", "model_probability", "horizon"}
    if not required.issubset(frame.columns):
        raise ValueError(f"score file missing columns: {required - set(frame.columns)}")
    frame = frame.loc[frame.horizon == horizon].copy()
    frame["date"] = frame.date.map(_key).str.zfill(8)
    frame["theme_code"] = frame.theme_code.map(_key)
    frame = frame.dropna(subset=["model_probability"])
    frame = frame.sort_values(["date", "model_probability", "theme_code"],
                              ascending=[True, False, True])
    return frame.groupby("date", as_index=False, sort=True).first()


def fetch_theme_members(session: requests.Session, date: str, theme_code: str,
                        page_size: int = 30, max_pages: int = 100,
                        retries: int = 5, delay_seconds: float = 0.15):
    members, calls = [], 0
    for page in range(max_pages):
        body = {
            "TSZB_Type": 0, "TSZB": 0, "Order": 1,
            "UserID": "XXXXXX", "IsZZ": 0, "IsKZZType": 0,
            "filterType": 0, "PlateID": theme_code,
            "a": "ZhiShuStockList_W8", "c": "ZhiShuRanking",
            "st": page_size, "Date": date,
            "Index": page * page_size, "PhoneOSNew": 1,
            "apiv": "w40", "Type": 6,
        }
        for attempt in range(retries):
            try:
                calls += 1
                response = session.post(
                    API_URL, data=body, headers={"User-Agent": USER_AGENT}, timeout=25)
                response.raise_for_status()
                payload = response.json()
                if str(payload.get("errcode", "0")) != "0":
                    if str(payload.get("errcode")) == "1020":
                        raise NoDataDay(f"no members for {date}/{theme_code}")
                    raise RuntimeError(
                        f"API error {payload.get('errcode')}: {payload.get('errmsg', '')}")
                response_days = payload.get("Day") or []
                if response_days and str(response_days[0]) != date:
                    raise RuntimeError(
                        f"API date mismatch: requested {date}, got {response_days[0]}")
                page_rows = payload.get("list") or []
                if not isinstance(page_rows, list):
                    raise RuntimeError("API list field is not a list")
                members.extend(page_rows)
                if len(page_rows) < page_size:
                    unique = []
                    seen = set()
                    for row in members:
                        if not isinstance(row, list) or not row:
                            raise RuntimeError("malformed historical constituent row")
                        code = _key(row[0])
                        if code not in seen:
                            seen.add(code)
                            unique.append(row)
                    return unique, calls
                time.sleep(delay_seconds + random.uniform(0.0, delay_seconds))
                break
            except NoDataDay:
                raise
            except Exception:
                if attempt + 1 >= retries:
                    raise
                time.sleep(min(2 ** attempt, 12) + random.uniform(0.0, 0.5))
    raise RuntimeError(f"pagination exceeded {max_pages} pages for {date}/{theme_code}")


def _write_json_atomic(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def run(args):
    picks = select_daily_themes(args.scores, args.horizon)
    start_date = getattr(args, "start_date", "00000000")
    end_date = getattr(args, "end_date", "99999999")
    picks = picks.loc[(picks.date >= start_date) & (picks.date <= end_date)]
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    day_dir = output / "days"
    day_dir.mkdir(exist_ok=True)
    manifest_path = output / "manifest.csv"
    if manifest_path.exists():
        old = pd.read_csv(manifest_path, dtype={"date": str})
        manifest_rows = {str(row.date): row._asdict()
                         for row in old.itertuples(index=False)}
    else:
        manifest_rows = {}
    session = requests.Session()

    for position, pick in enumerate(picks.itertuples(index=False), 1):
        day_key = str(pick.date)
        date = f"{day_key[:4]}-{day_key[4:6]}-{day_key[6:8]}"
        theme_code = str(pick.theme_code)
        target = day_dir / f"{day_key}.json"
        previous = manifest_rows.get(day_key, {})
        if previous.get("status") in {"ok", "no_data"} and \
                (previous.get("status") == "no_data" or target.exists()):
            continue
        try:
            members, calls = fetch_theme_members(
                session, date, theme_code, page_size=args.page_size,
                max_pages=args.max_pages, retries=args.retries,
                delay_seconds=args.delay_seconds)
            _write_json_atomic(target, {
                "date": day_key, "theme_code": theme_code,
                "theme_probability": float(pick.model_probability),
                "horizon": args.horizon,
                "source": "longhu historical theme constituent API",
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "request_count": calls, "member_count": len(members),
                "members": members,
            })
            manifest_rows[day_key] = {
                "date": day_key, "theme_code": theme_code,
                "status": "ok" if members else "no_data",
                "member_count": len(members), "request_count": calls,
                "error": "",
            }
        except NoDataDay:
            manifest_rows[day_key] = {
                "date": day_key, "theme_code": theme_code,
                "status": "no_data", "member_count": 0,
                "request_count": 1, "error": "",
            }
        except Exception as exc:
            manifest_rows[day_key] = {
                "date": day_key, "theme_code": theme_code,
                "status": "error", "member_count": 0,
                "request_count": 0, "error": f"{type(exc).__name__}: {exc}",
            }
        pd.DataFrame(manifest_rows.values()).sort_values("date").to_csv(
            manifest_path, index=False, encoding="utf-8-sig")
        if position % args.progress_every == 0 or position == len(picks):
            manifest = pd.DataFrame(manifest_rows.values())
            print(f"{position}/{len(picks)} picks; "
                  f"ok={(manifest.status == 'ok').sum()}, "
                  f"no_data={(manifest.status == 'no_data').sum()}, "
                  f"errors={(manifest.status == 'error').sum()}", flush=True)
        time.sleep(args.date_delay_seconds)

    manifest = pd.DataFrame(manifest_rows.values()).sort_values("date")
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    summary = {
        "scores": str(args.scores.resolve()), "horizon": args.horizon,
        "picked_dates": int(len(picks)),
        "downloaded_days": int((manifest.status == "ok").sum()),
        "no_data_days": int((manifest.status == "no_data").sum()),
        "error_days": int((manifest.status == "error").sum()),
        "manifest": str(manifest_path.resolve()),
    }
    (output / "download_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start-date", default="00000000")
    parser.add_argument("--end-date", default="99999999")
    parser.add_argument("--page-size", type=int, default=30)
    parser.add_argument("--max-pages", type=int, default=100)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--delay-seconds", type=float, default=0.12)
    parser.add_argument("--date-delay-seconds", type=float, default=0.12)
    parser.add_argument("--progress-every", type=int, default=20)
    run(parser.parse_args())
