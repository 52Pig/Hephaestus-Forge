"""Validate dated Baostock industry JSONL files without treating them as share-capital data."""
from __future__ import annotations

import argparse
import json
import re
from datetime import date
from pathlib import Path


def valid_file(path: Path) -> dict:
    match = re.search(r"metadata_(\d{8})\.jsonl$", path.name)
    expected = date(int(match.group(1)[:4]), int(match.group(1)[4:6]), int(match.group(1)[6:])).isoformat() if match else None
    rows = 0
    codes = set()
    errors = []
    source_dates = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        rows += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            errors.append(f"line {line_no}: invalid_json")
            continue
        code = str(row.get("code", ""))
        if not re.fullmatch(r"\d{6}", code): errors.append(f"line {line_no}: invalid_code")
        if code in codes: errors.append(f"line {line_no}: duplicate_code")
        codes.add(code)
        if row.get("asof_date") != expected: errors.append(f"line {line_no}: asof_date")
        source = str(row.get("source_update_date", ""))
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", source) or (expected and source > expected):
            errors.append(f"line {line_no}: source_update_date")
        source_dates.add(source)
    return {"file": str(path), "rows": rows, "unique_codes": len(codes), "source_update_dates": sorted(source_dates), "errors": errors[:20], "passed": not errors}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("metadata_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = [valid_file(path) for path in sorted(args.metadata_dir.glob("*/metadata_*.jsonl"))]
    result = {"files": len(results), "passed": sum(item["passed"] for item in results), "failed": sum(not item["passed"] for item in results), "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("files", "passed", "failed")}, ensure_ascii=False))
    if result["failed"]: raise SystemExit(2)


if __name__ == "__main__": main()
