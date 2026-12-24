"""Resumable BaoStock qfq daily-close download for historical PIT constituents."""
from __future__ import annotations

import argparse
import json
import time
import socket
from pathlib import Path

import baostock as bs
import pandas as pd


def historical_codes(metadata: Path) -> list[str]:
    counts: dict[str, int] = {}
    snapshot_files = [path for path in metadata.glob("*/metadata_*.jsonl")
                      if path.parent.name.isdigit()
                      and 2017 <= int(path.parent.name) <= 2021]
    for path in sorted(snapshot_files):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    code = str(json.loads(line).get("code", ""))
                except json.JSONDecodeError:
                    continue
                if len(code) == 6 and code.isdigit():
                    counts[code] = counts.get(code, 0) + 1
    # Prioritize codes with repeated appearances in dated PIT snapshots; these
    # are the names most useful for evaluating the covered industry universe.
    # Current BaoStock universe excludes long-delisted codes. Prioritize names
    # most frequently present in the latest PIT snapshots, then historical
    # frequency; this maximizes usable coverage rather than spending calls on
    # old codes already recorded as no-data.
    latest_counts: dict[str, int] = {}
    for path in metadata.glob("*/metadata_*.jsonl"):
        if not path.parent.name.isdigit() or not (2017 <= int(path.parent.name) <= 2021):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            code = str(row.get("code", ""))
            if len(code) == 6 and code.isdigit() and row.get("industry"):
                latest_counts[code] = latest_counts.get(code, 0) + 1
    return sorted(counts, key=lambda code: (-latest_counts.get(code, 0), -counts[code], code))


def market_code(code: str) -> str:
    if code.startswith("6"):
        return "sh." + code
    if code.startswith(("4", "8", "92")) or (code.startswith("9") and not code.startswith("900")):
        return ""
    if code.startswith(("4", "8")):
        return "bj." + code
    return "sz." + code


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=Path(r"D:\tool\dataset\a_share_metadata"))
    parser.add_argument("--output", type=Path, default=Path(r"D:\tool\dataset\baostock_qfq_daily_2017_2021"))
    parser.add_argument("--start", default="2017-01-01")
    parser.add_argument("--end", default="2021-12-31")
    parser.add_argument("--retry", type=int, default=3)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--request-timeout", type=int, default=20)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    socket.setdefaulttimeout(args.request_timeout)
    codes = historical_codes(args.metadata)
    done = {p.stem for p in args.output.glob("*.csv") if p.stat().st_size > 64}
    manifest_path = args.output / "download_manifest.json"
    old_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    statuses = old_manifest.get("statuses", {})
    # Empty results are retried on later runs; only valid files and explicitly
    # unsupported exchange codes are terminal statuses.
    pending = [code for code in codes if code not in done and statuses.get(code) not in {"unsupported", "no_data"}][:args.limit]
    print(f"universe={len(codes)} downloaded={len(done)} pending={len(pending)}", flush=True)
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"BaoStock login failed: {login.error_msg}")
    ok = failed = empty = 0
    failures = old_manifest.get("failures", [])
    started = time.monotonic()
    try:
        for number, code in enumerate(pending, 1):
            market = market_code(code)
            if not market:
                statuses[code] = "unsupported"
                continue
            success = False
            reason = ""
            for attempt in range(args.retry):
                try:
                    result = bs.query_history_k_data_plus(
                        market, "date,code,close,adjustflag", args.start, args.end,
                        frequency="d", adjustflag="2")
                    if result.error_code != "0":
                        reason = result.error_msg
                        raise RuntimeError(f"Baostock {result.error_code}: {result.error_msg}")
                    frame = result.get_data()
                    if frame.empty:
                        empty += 1
                        reason = "empty_result"
                        statuses[code] = "no_data"
                        success = True
                        break
                    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
                    frame = frame.dropna(subset=["date", "close"])
                    target = args.output / f"{code}.csv"
                    temp = target.with_suffix(".csv.tmp")
                    frame.to_csv(temp, index=False, encoding="utf-8-sig")
                    temp.replace(target)
                    ok += 1
                    statuses[code] = "ok"
                    success = True
                    break
                except Exception as exc:  # network/service interruptions are resumable
                    reason = f"{type(exc).__name__}: {exc}".encode("utf-8", errors="replace").decode("utf-8")
                    try:
                        bs.logout()
                    except Exception:
                        pass
                    relogin = bs.login()
                    if relogin.error_code != "0":
                        reason += f"; relogin failed: {relogin.error_msg}"
                    time.sleep(1.0 + attempt)
            if not success:
                failed += 1
                failures.append({"code": code, "error": reason})
                statuses[code] = "error"
            if number % 25 == 0 or number == len(pending):
                elapsed = time.monotonic() - started
                print(f"progress={number}/{len(pending)} ok={ok} empty={empty} failed={failed} elapsed_min={elapsed/60:.1f}", flush=True)
                (args.output / "download_failures.json").write_text(
                    json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
                manifest_path.write_text(json.dumps({"statuses": statuses, "failures": failures},
                                                    ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        bs.logout()
    manifest = {"source": "BaoStock query_history_k_data_plus; adjustflag=2 (qfq)",
                "start": args.start, "end": args.end,
                "universe_count": len(codes), "already_downloaded": len(done),
                "batch_limit": args.limit, "pending_after_batch": max(0, len(codes) - len(done) - ok - empty - failed),
                "downloaded_now": ok, "empty_or_unsupported": empty,
                "failed_now": failed,
                "elapsed_minutes": round((time.monotonic() - started) / 60, 2),
                "downloaded_count": len(list(args.output.glob("[0-9][0-9][0-9][0-9][0-9][0-9].csv"))),
                "status_counts": {status: sum(value == status for value in statuses.values())
                                  for status in ("ok", "no_data", "unsupported", "error")}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
