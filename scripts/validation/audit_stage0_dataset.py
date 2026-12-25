"""Read-only inventory for Stage 0 A-share RL data dependencies.

The output is a coverage inventory, not a pass/fail approval of point-in-time
validity, corporate-action accounting, or execution quality.

Usage:
  python scripts/validation/audit_stage0_dataset.py
  python scripts/validation/audit_stage0_dataset.py --data-root D:\\tool\\dataset --json-out outputs/stage0_inventory.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo


DEFAULT_ROOT = Path(r"D:\tool\dataset")


def csv_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return next(csv.reader(handle), [])


def inspect_delimited_file(path: Path) -> dict[str, Any]:
    """Read first/last rows and count rows; intended for modest daily files."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        first = next(reader, None)
        count = 0 if first is None else 1
        last = first
        for row in reader:
            count += 1
            last = row
    date_key = next((key for key in ("date", "trade_date", "asof_date")
                     if first and key in first), None)
    return {
        "rows": count,
        "first_date": first.get(date_key) if first and date_key else None,
        "last_date": last.get(date_key) if last and date_key else None,
        "header": list(first) if first else csv_header(path),
    }


def audit_industry_snapshots(root: Path) -> dict[str, Any]:
    directory = root / "a_share_metadata"
    by_year: dict[str, dict[str, Any]] = {}
    total_rows = empty_industry = prior_updates = same_day_updates = future_updates = st_name_rows = 0
    total_duplicate_codes = duplicate_dates = malformed_rows = 0
    all_dates: list[str] = []
    for year_dir in sorted(p for p in directory.iterdir() if p.is_dir()) if directory.exists() else []:
        files = sorted(year_dir.glob("metadata_*.jsonl"))
        stats = {"snapshot_files": len(files), "first_snapshot": None, "last_snapshot": None,
                 "rows": 0, "empty_industry_rows": 0, "duplicate_code_excess": 0,
                 "duplicate_snapshot_files": 0, "source_update_prior": 0,
                 "source_update_same_day": 0, "source_update_future": 0,
                 "parse_errors": 0, "min_unique_codes_per_snapshot": None,
                 "max_unique_codes_per_snapshot": None}
        unique_counts: list[int] = []
        for path in files:
            asof = path.stem.removeprefix("metadata_")
            asof_iso = f"{asof[:4]}-{asof[4:6]}-{asof[6:8]}" if len(asof) == 8 else asof
            all_dates.append(asof)
            codes: Counter[str] = Counter()
            try:
                with path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        if not line.strip():
                            continue
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            malformed_rows += 1
                            stats["parse_errors"] += 1
                            continue
                        stats["rows"] += 1
                        total_rows += 1
                        code = str(row.get("code", ""))
                        codes[code] += 1
                        if not row.get("industry"):
                            stats["empty_industry_rows"] += 1
                            empty_industry += 1
                        if re.match(r"^\*?ST", str(row.get("name", "")).strip(), re.IGNORECASE):
                            st_name_rows += 1
                        update = str(row.get("source_update_date", ""))
                        if update and asof_iso:
                            if update < asof_iso:
                                stats["source_update_prior"] += 1
                                prior_updates += 1
                            elif update == asof_iso:
                                stats["source_update_same_day"] += 1
                                same_day_updates += 1
                            else:
                                stats["source_update_future"] += 1
                                future_updates += 1
            except (OSError, UnicodeError):
                stats["parse_errors"] += 1
                malformed_rows += 1
                continue
            excess = sum(n - 1 for n in codes.values() if n > 1)
            stats["duplicate_code_excess"] += excess
            total_duplicate_codes += excess
            if excess:
                stats["duplicate_snapshot_files"] += 1
                duplicate_dates += 1
            unique_counts.append(len(codes))
        if files:
            stats["first_snapshot"] = files[0].stem.removeprefix("metadata_")
            stats["last_snapshot"] = files[-1].stem.removeprefix("metadata_")
        if unique_counts:
            stats["min_unique_codes_per_snapshot"] = min(unique_counts)
            stats["max_unique_codes_per_snapshot"] = max(unique_counts)
        by_year[year_dir.name] = stats
    sorted_dates = sorted(all_dates)
    gaps = []
    for left, right in zip(sorted_dates, sorted_dates[1:]):
        try:
            calendar_gap = (date.fromisoformat(right) - date.fromisoformat(left)).days
        except ValueError:
            continue
        if calendar_gap > 5:
            gaps.append({"previous": left, "next": right, "calendar_days": calendar_gap})
    return {
        "path": str(directory),
        "years": by_year,
        "total_snapshot_files": len(all_dates),
        "total_rows": total_rows,
        "empty_industry_rows": empty_industry,
        "empty_industry_rate": empty_industry / total_rows if total_rows else None,
        "st_prefixed_name_rows": st_name_rows,
        "duplicate_code_excess": total_duplicate_codes,
        "duplicate_snapshot_files": duplicate_dates,
        "source_update_prior": prior_updates,
        "source_update_same_day": same_day_updates,
        "source_update_future": future_updates,
        "parse_errors": malformed_rows,
        "snapshot_gaps_over_5_calendar_days": gaps,
    }


def audit_daily_json(root: Path, relative: str, pattern: str) -> dict[str, Any]:
    directory = root / relative
    files = sorted(directory.rglob(pattern)) if directory.exists() else []
    dates = [p.stem.rsplit("_", 1)[-1] for p in files]
    return {
        "path": str(directory),
        "file_count": len(files),
        "first_filename_date": min(dates) if dates else None,
        "last_filename_date": max(dates) if dates else None,
        "years_present": sorted({d[:4] for d in dates if len(d) >= 4}),
    }


def _filename_date(path: Path) -> str | None:
    match = re.search(r"(\d{8})$", path.stem)
    return match.group(1) if match else None


def audit_quant_snapshot_directory(root: Path, relative: str, pattern: str,
                                   recursive: bool = False) -> dict[str, Any]:
    """Inventory snapshot files without treating a filename as valid data.

    The two quant_data trees are line-delimited JSON, but their schemas differ.
    This function deliberately does not normalize either schema; it records
    file-level usability and parses only a small deterministic sample.  Full
    field/PIT validation belongs to the source adapter audit.
    """
    directory = root / relative
    files = sorted(directory.rglob(pattern) if recursive else directory.glob(pattern)) \
        if directory.exists() else []
    empty = [p for p in files if p.stat().st_size == 0]
    nonempty = [p for p in files if p.stat().st_size > 0]
    sample_files = nonempty[:3]
    samples: list[dict[str, Any]] = []
    parse_errors = 0
    for path in sample_files:
        first = None
        try:
            with path.open("r", encoding="utf-8-sig") as handle:
                first_line = next((line for line in handle if line.strip()), None)
            if first_line is not None:
                first = json.loads(first_line)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            parse_errors += 1
            samples.append({"file": path.name, "parse_error": str(exc)})
            continue
        if isinstance(first, dict):
            key = next(iter(first), None)
            value = first.get(key) if key is not None else None
            samples.append({
                "file": path.name,
                "first_record_key": key,
                "first_record_keys": sorted(value) if isinstance(value, dict) else None,
            })
        else:
            samples.append({"file": path.name, "first_record_type": type(first).__name__})
    dates = [d for d in (_filename_date(p) for p in files) if d]
    nonempty_dates = [d for d in (_filename_date(p) for p in nonempty) if d]
    by_year: dict[str, dict[str, int]] = {}
    for path in files:
        d = _filename_date(path)
        if not d:
            continue
        year = d[:4]
        row = by_year.setdefault(year, {"file_count": 0, "empty_file_count": 0,
                                        "nonempty_file_count": 0})
        row["file_count"] += 1
        row["empty_file_count"] += int(path.stat().st_size == 0)
        row["nonempty_file_count"] += int(path.stat().st_size > 0)
    return {
        "path": str(directory),
        "file_count": len(files),
        "empty_file_count": len(empty),
        "empty_filename_dates": sorted(d for d in (_filename_date(p) for p in empty) if d),
        "nonempty_file_count": len(nonempty),
        "first_filename_date": min(dates) if dates else None,
        "last_filename_date": max(dates) if dates else None,
        "latest_nonempty_filename_date": max(nonempty_dates) if nonempty_dates else None,
        "years": by_year,
        "deterministic_parse_sample_count": len(samples),
        "deterministic_parse_errors": parse_errors,
        "deterministic_parse_samples": samples,
    }


def _read_symbol_record(path: Path, symbol_keys: set[str]) -> dict[str, Any]:
    """Read selected symbols from one line-delimited quant snapshot."""
    result: dict[str, Any] = {}
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                continue
            for key, value in obj.items():
                code = str(key)
                embedded = str(value.get("code", "")) if isinstance(value, dict) else ""
                if code in symbol_keys or embedded in symbol_keys:
                    result[code] = value
    return result


def _minute_summary(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if not record or not isinstance(record.get("d"), list) or not record["d"]:
        return None
    rows = record["d"]
    return {
        "row_count": len(rows),
        "first_timestamp": rows[0][0],
        "last_timestamp": rows[-1][0],
        "volume_sum": sum(float(row[5]) for row in rows),
        "amount_sum": sum(float(row[6]) for row in rows),
        "first_ohlc": rows[0][1:5],
        "last_close": rows[-1][4],
    }


def audit_quant_alignment_sample(root: Path) -> dict[str, Any]:
    """Compare the two minute schemas and raw daily bars on one fixed date.

    This is a reproducible diagnostic sample, not a full-market certification.
    """
    trade_date = "20240506"
    symbols = {"000001.SZ", "600051.SH", "000001", "600051"}
    source_path = root / "source_data" / "quant_data" / "2024" \
        / f"hs_quant_base_{trade_date}.json"
    root_path = root / "quant_data" / f"hs_quant_base_{trade_date}.json"
    result: dict[str, Any] = {
        "trade_date": trade_date,
        "symbols": {},
        "note": "diagnostic sample only; not a full-market quality signoff",
    }
    source = _read_symbol_record(source_path, symbols) if source_path.exists() else {}
    current = _read_symbol_record(root_path, symbols) if root_path.exists() else {}
    for code6 in ("000001", "600051"):
        symbol = next((s for s in symbols if s.startswith(code6)), code6)
        source_record = source.get(f"{code6}.SZ") or source.get(f"{code6}.SH")
        current_record = current.get(code6)
        daily_path = root / "csv_data" / f"{code6}.csv"
        daily = None
        if daily_path.exists():
            with daily_path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    if row.get("date") == "2024-05-06":
                        daily = {k: row.get(k) for k in
                                 ("open", "high", "low", "close", "volume", "amount")}
                        break
        result["symbols"][code6] = {
            "source_symbol": source_record.get("code") if source_record else None,
            "source_info": source_record.get("i") if source_record else None,
            "source_minutes": _minute_summary(source_record),
            "current_symbol": current_record.get("code") if current_record else None,
            "current_info": current_record.get("i") if current_record else None,
            "current_minutes": _minute_summary(current_record),
            "raw_daily": daily,
        }
    return result


def audit_quant_alignment_grid(
    root: Path,
    *,
    trade_dates: tuple[str, ...] = ("20240506", "20241231", "20250630", "20251231", "20260921"),
    symbols: tuple[str, ...] = ("000001", "000002", "002594", "300750", "600000", "600051", "601318", "688001"),
) -> dict[str, Any]:
    """Compare a fixed stratified date/symbol grid across minute and daily sources.

    Results establish only the sampled schema/unit mismatch.  The fixed grid
    makes reruns comparable and intentionally does not infer missing data as
    suspension or certify a whole source tree.
    """
    samples: list[dict[str, Any]] = []
    missing: list[dict[str, str]] = []
    missing_grid_cells = 0
    for trade_date in trade_dates:
        date_dir = root / "source_data" / "quant_data" / trade_date[:4]
        source_path = date_dir / f"hs_quant_base_{trade_date}.json"
        current_path = root / "quant_data" / f"hs_quant_base_{trade_date}.json"
        if not source_path.exists() or not current_path.exists():
            missing.append({"trade_date": trade_date,
                            "source_exists": str(source_path.exists()).lower(),
                            "current_exists": str(current_path.exists()).lower()})
            missing_grid_cells += len(symbols)
            continue
        normalized_symbols = {f"{code}.SZ" for code in symbols} | {
            f"{code}.SH" for code in symbols
        } | set(symbols)
        source_records = _read_symbol_record(source_path, normalized_symbols)
        current_records = _read_symbol_record(current_path, normalized_symbols)
        for code in symbols:
            source_record = next((value for key, value in source_records.items()
                                  if key.startswith(code)), None)
            current_record = next((value for key, value in current_records.items()
                                   if key.startswith(code)), None)
            daily_path = root / "csv_data" / f"{code}.csv"
            daily = None
            if daily_path.exists():
                with daily_path.open("r", encoding="utf-8-sig", newline="") as handle:
                    for row in csv.DictReader(handle):
                        if row.get("date") in {f"{trade_date[:4]}-{trade_date[4:6]}-{trade_date[6:]}", trade_date}:
                            daily = {field: row.get(field) for field in
                                     ("open", "high", "low", "close", "volume", "amount")}
                            break
            if source_record is None or current_record is None or daily is None:
                missing.append({"trade_date": trade_date, "symbol": code,
                                "source_record": str(source_record is not None).lower(),
                                "current_record": str(current_record is not None).lower(),
                                "daily_bar": str(daily is not None).lower()})
                missing_grid_cells += 1
                continue
            source_minutes = _minute_summary(source_record)
            current_minutes = _minute_summary(current_record)
            daily_volume = float(daily["volume"])
            daily_amount = float(daily["amount"])
            samples.append({
                "trade_date": trade_date,
                "symbol": code,
                "source_minutes": source_minutes,
                "current_minutes": current_minutes,
                "raw_daily": daily,
                "source_to_current_volume_ratio": (
                    source_minutes["volume_sum"] / current_minutes["volume_sum"]
                    if current_minutes["volume_sum"] else None
                ),
                "current_to_daily_volume_ratio": (
                    current_minutes["volume_sum"] / daily_volume if daily_volume else None
                ),
                "source_to_daily_amount_ratio": (
                    source_minutes["amount_sum"] / daily_amount if daily_amount else None
                ),
                "current_to_daily_amount_ratio": (
                    current_minutes["amount_sum"] / daily_amount if daily_amount else None
                ),
            })
    ratios = [row["source_to_current_volume_ratio"] for row in samples
              if row["source_to_current_volume_ratio"] is not None]
    return {
        "trade_dates": list(trade_dates),
        "symbols": list(symbols),
        "requested_sample_count": len(trade_dates) * len(symbols),
        "matched_sample_count": len(samples),
        "missing_sample_count": len(missing),
        "missing_grid_cell_count": missing_grid_cells,
        "source_to_current_volume_ratio_min": min(ratios) if ratios else None,
        "source_to_current_volume_ratio_max": max(ratios) if ratios else None,
        "samples": samples,
        "missing": missing,
        "note": "fixed diagnostic sample only; not a full-market quality signoff",
    }


def audit_bar_files(root: Path) -> dict[str, Any]:
    directory = root / "csv_data"
    files = sorted(directory.glob("*.csv")) if directory.exists() else []
    sampled = []
    observed_first_dates: list[str] = []
    observed_last_dates: list[str] = []
    header_counts: Counter[tuple[str, ...]] = Counter()
    if files:
        for path in files:
            with path.open("rb") as handle:
                first_line = handle.readline().decode("utf-8-sig", errors="replace").strip()
                first_data_line = handle.readline().decode("utf-8-sig", errors="replace").strip()
                handle.seek(0, 2)
                size = handle.tell()
                pos = size - 1
                while pos > 0:
                    handle.seek(pos)
                    if handle.read(1) not in (b"\n", b"\r"):
                        break
                    pos -= 1
                while pos > 0:
                    handle.seek(pos - 1)
                    if handle.read(1) in (b"\n", b"\r"):
                        break
                    pos -= 1
                handle.seek(pos)
                last_line = handle.readline().decode("utf-8-sig", errors="replace").strip()
            header = tuple(next(csv.reader([first_line]), []))
            # Bar files use a stable first-column date and end with one data row.
            first_date = first_data_line.split(",", 1)[0].strip()
            last_date = last_line.split(",", 1)[0]
            if first_date.lower() == "date":
                first_date = ""
            if first_date:
                observed_first_dates.append(first_date)
            if last_date and last_date.lower() != "date":
                observed_last_dates.append(last_date)
            header_counts[header] += 1
        stride = max(1, len(files) // 40)
        for path in files[::stride][:40]:
            info = inspect_delimited_file(path)
            sampled.append({"file": path.name, "rows": info["rows"],
                            "first_date": info["first_date"], "last_date": info["last_date"],
                            "header": info["header"]})
    return {
        "path": str(directory),
        "file_count": len(files),
        "header_examples": {p.name: csv_header(p) for p in files[:3]},
        "header_variants": {" | ".join(k): v for k, v in header_counts.items()},
        "observed_first_bar_date_range": [min(observed_first_dates), max(observed_first_dates)]
        if observed_first_dates else None,
        "observed_last_bar_date_range": [min(observed_last_dates), max(observed_last_dates)]
        if observed_last_dates else None,
        "deterministic_sample_count": len(sampled),
        "deterministic_samples": sampled,
    }


def audit_bar_row_quality(root: Path, *, sample_limit: int = 20) -> dict[str, Any]:
    """Stream every daily-bar row and count structural/data-quality failures.

    This is a diagnostic inventory only: it does not infer halts, price limits,
    listing status, or whether a vendor field is point-in-time safe.
    """
    directory = root / "csv_data"
    files = sorted(directory.glob("*.csv")) if directory.exists() else []
    totals = Counter()
    examples: list[dict[str, str]] = []
    per_file_failures = Counter()
    source_files: list[dict[str, Any]] = []
    for path in files:
        seen_dates: set[str] = set()
        try:
            digest = hashlib.sha256()
            with path.open("rb") as raw_stream:
                for chunk in iter(lambda: raw_stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            source_files.append({"file": path.name, "sha256": digest.hexdigest(),
                                 "size_bytes": path.stat().st_size})
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                required = {"date", "open", "high", "low", "close", "volume", "amount"}
                headers = set(reader.fieldnames or ())
                missing_headers = sorted(required - headers)
                if missing_headers:
                    totals["files_missing_required_headers"] += 1
                    per_file_failures[path.name] += 1
                    if len(examples) < sample_limit:
                        examples.append({"file": path.name, "issue": "missing_headers",
                                         "detail": ",".join(missing_headers)})
                    continue
                totals["files_with_adj_factor"] += int("adj_factor" in headers)
                for line_no, row in enumerate(reader, 2):
                    totals["rows"] += 1
                    trade_date = str(row.get("date", "")).strip()
                    try:
                        if re.fullmatch(r"\d{8}", trade_date):
                            datetime.strptime(trade_date, "%Y%m%d")
                        else:
                            date.fromisoformat(trade_date)
                    except (TypeError, ValueError):
                        totals["invalid_date_rows"] += 1
                        per_file_failures[path.name] += 1
                        if len(examples) < sample_limit:
                            examples.append({"file": path.name, "row": str(line_no),
                                             "issue": "invalid_date", "value": trade_date})
                    if trade_date:
                        if trade_date in seen_dates:
                            totals["duplicate_symbol_date_rows"] += 1
                            per_file_failures[path.name] += 1
                            if len(examples) < sample_limit:
                                examples.append({"file": path.name, "row": str(line_no),
                                                 "issue": "duplicate_date", "value": trade_date})
                        seen_dates.add(trade_date)
                    parsed: dict[str, float] = {}
                    for field in ("open", "high", "low", "close", "volume", "amount"):
                        try:
                            value = float(row.get(field, ""))
                            if not (value == value and abs(value) != float("inf")):
                                raise ValueError
                            parsed[field] = value
                        except (TypeError, ValueError):
                            totals[f"invalid_{field}_rows"] += 1
                            per_file_failures[path.name] += 1
                            if len(examples) < sample_limit:
                                examples.append({"file": path.name, "row": str(line_no),
                                                 "issue": f"invalid_{field}",
                                                 "value": str(row.get(field, ""))})
                    if all(name in parsed for name in ("open", "high", "low", "close")):
                        o, h, low, c = (parsed[name] for name in ("open", "high", "low", "close"))
                        if o == 0 and h == 0 and low == 0 and c == 0:
                            totals["all_zero_ohlc_rows"] += 1
                        if min(o, h, low, c) <= 0 or h < max(o, low, c) or low > min(o, h, c):
                            totals["invalid_ohlc_rows"] += 1
                            per_file_failures[path.name] += 1
                            if len(examples) < sample_limit:
                                examples.append({"file": path.name, "row": str(line_no),
                                                 "issue": "invalid_ohlc", "value": str((o, h, low, c))})
                    if "volume" in parsed:
                        if parsed["volume"] < 0:
                            totals["negative_volume_rows"] += 1
                            per_file_failures[path.name] += 1
                        elif parsed["volume"] == 0:
                            totals["zero_volume_rows"] += 1
                    if "amount" in parsed:
                        if parsed["amount"] < 0:
                            totals["negative_amount_rows"] += 1
                            per_file_failures[path.name] += 1
                        elif parsed["amount"] == 0:
                            totals["zero_amount_rows"] += 1
                    if "adj_factor" in headers:
                        raw_factor = str(row.get("adj_factor", "")).strip()
                        if not raw_factor:
                            totals["missing_adj_factor_rows"] += 1
                            valid_factor = False
                        else:
                            try:
                                factor = float(raw_factor)
                            except (TypeError, ValueError):
                                totals["malformed_adj_factor_rows"] += 1
                                valid_factor = False
                            else:
                                valid_factor = factor > 0 and factor == factor and abs(factor) != float("inf")
                                if not valid_factor:
                                    totals["nonpositive_or_nonfinite_adj_factor_rows"] += 1
                        totals["adj_factor_rows"] += 1
                        if not valid_factor:
                            totals["invalid_adj_factor_rows"] += 1
                            per_file_failures[path.name] += 1
        except (OSError, UnicodeError, csv.Error) as exc:
            totals["unreadable_files"] += 1
            per_file_failures[path.name] += 1
            if len(examples) < sample_limit:
                examples.append({"file": path.name, "issue": "unreadable_file", "detail": str(exc)})
    return {
        "path": str(directory),
        "file_count": len(files),
        "source_manifest_sha256": hashlib.sha256("\n".join(
            f"{item['file']}\0{item['sha256']}\0{item['size_bytes']}" for item in source_files
        ).encode("utf-8")).hexdigest(),
        "source_files": source_files,
        "counts": dict(totals),
        "files_with_any_issue": len(per_file_failures),
        "sample_limit": sample_limit,
        "examples": examples,
        "note": "structural diagnostics only; not a Stage 0 signoff",
    }


def audit_pools(root: Path) -> dict[str, Any]:
    result = {}
    for filename in ("index_pools.json", "stock_pools.json"):
        path = root / filename
        if not path.exists():
            result[filename] = {"exists": False}
            continue
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            first = next(iter(obj.items())) if isinstance(obj, dict) and obj else (None, None)
            value = first[1]
            result[filename] = {
                "exists": True,
                "top_level_item_count": len(obj) if isinstance(obj, dict) else None,
                "has_meta_key": isinstance(obj, dict) and ".meta" in obj,
                "first_key": first[0],
                "first_value_keys": sorted(value) if isinstance(value, dict) else None,
                "first_value_sample": value,
            }
        except (OSError, json.JSONDecodeError) as exc:
            result[filename] = {"exists": True, "parse_error": str(exc)}
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    root = args.data_root.resolve()
    inventory = {
        "inventory_schema_version": "2.0.0",
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "audit_kind": "read_only_coverage_inventory_not_stage0_signoff",
        "data_root": str(root),
        "industry_snapshots": audit_industry_snapshots(root),
        "source_quant_data": audit_quant_snapshot_directory(
            root, "source_data/quant_data", "hs_quant_base_*.json", recursive=True),
        "root_quant_data": audit_quant_snapshot_directory(
            root, "quant_data", "hs_quant_base_*.json"),
        "quant_alignment_sample": audit_quant_alignment_sample(root),
        "quant_alignment_grid": audit_quant_alignment_grid(root),
        "raw_bars": audit_bar_files(root),
        "raw_bar_row_quality": audit_bar_row_quality(root),
        "baostock_qfq_daily": {
            "path": str(root / "baostock_qfq_daily_2017_2021"),
            "file_count_recursive": sum(1 for p in (root / "baostock_qfq_daily_2017_2021").rglob("*.csv"))
            if (root / "baostock_qfq_daily_2017_2021").exists() else 0,
        },
        "pool_files": audit_pools(root),
        "expected_but_absent_paths": [
            str(root / "source_data" / "a_share_metadata"),
            str(root / "source_data" / "csv_data"),
            str(root / "source_data" / "baostock_qfq_daily_2017_2021"),
        ],
    }
    rendered = json.dumps(inventory, ensure_ascii=False, indent=2)
    print(rendered)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

