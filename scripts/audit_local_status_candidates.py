"""Read-only inventory of known local files that look like trading-status sources.

This tool reports file structure only. A matching name, a parseable JSON file,
or an aggregate market statistic does not establish point-in-time status data.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any


SYMBOL_RE = re.compile(r"^[0-9]{6}(\.(SH|SZ|BJ))?$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_json(path: Path, root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(path.relative_to(root)),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        result.update({"parse_status": "FAIL", "error": str(exc)})
        return result
    result["parse_status"] = "PASS"
    result["top_level_type"] = type(value).__name__
    if isinstance(value, dict):
        result["top_level_keys"] = sorted(str(key) for key in value)
        result["top_level_item_count"] = len(value)
        result["symbol_key_count"] = sum(isinstance(key, str) and bool(SYMBOL_RE.fullmatch(key)) for key in value)
    elif isinstance(value, list):
        result["top_level_item_count"] = len(value)
        result["symbol_key_count"] = sum(
            isinstance(row, dict) and any(
                isinstance(row.get(key), str) and bool(SYMBOL_RE.fullmatch(row[key]))
                for key in ("symbol", "code", "stock", "stock_code")
            )
            for row in value
        )
    else:
        result["top_level_item_count"] = None
        result["symbol_key_count"] = 0
    result["contains_symbol_level_rows"] = result["symbol_key_count"] > 0
    return result


def audit_candidates(dataset_root: Path) -> dict[str, Any]:
    root = dataset_root.resolve()
    kpl_files = sorted((root / "kpl_data").glob("*/limit_up_list.json"))
    strength_files = sorted((root / "logs").glob("v1_daily_limit_strength_data_*.json"))
    kpl = [_inspect_json(path, root) for path in kpl_files]
    strength = [_inspect_json(path, root) for path in strength_files]
    all_files = kpl + strength
    return {
        "audit_kind": "local_trading_status_candidate_inventory",
        "status": "DIAGNOSTIC_ONLY",
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "dataset_root": str(root),
        "candidate_groups": {
            "kpl_limit_up_list": {
                "file_count": len(kpl),
                "files": kpl,
                "all_parseable_json_empty_objects": bool(kpl) and all(
                    row.get("parse_status") == "PASS"
                    and row.get("top_level_type") == "dict"
                    and row.get("top_level_item_count") == 0
                    for row in kpl
                ),
            },
            "daily_limit_strength_logs": {
                "file_count": len(strength),
                "files": strength,
                "symbol_level_rows_found": sum(row.get("symbol_key_count", 0) for row in strength),
            },
        },
        "summary": {
            "candidate_file_count": len(all_files),
            "parse_failures": sum(row.get("parse_status") != "PASS" for row in all_files),
            "symbol_level_records_detected": sum(row.get("symbol_key_count", 0) for row in all_files),
            "valid_pit_status_source_confirmed": False,
        },
        "limitations": [
            "Only the explicitly named candidate patterns under kpl_data and logs are examined.",
            "Filename dates and parseable structures do not prove as-of visibility, field meaning, historical completeness, or source licensing.",
            "Aggregate limit-strength statistics are not per-security upper/lower-limit, suspension, listing, or delisting records.",
            "This inventory cannot unblock Stage 0 without a source-backed PIT status contract and independent reconciliation.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = audit_candidates(args.dataset_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(args.output)
    print(json.dumps(report["summary"], ensure_ascii=False, sort_keys=True))
    return 1 if report["summary"]["parse_failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
