"""Validate every row of a dated metadata JSONL snapshot."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def validate(path: Path) -> dict:
    errors = Counter()
    seen = set()
    rows = 0
    valid = 0
    missing_float = missing_total = missing_industry = 0
    ranges = {"float_shares": [math.inf, -math.inf], "total_shares": [math.inf, -math.inf]}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            rows += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                errors["invalid_json"] += 1
                continue
            code, asof = str(row.get("code", "")), str(row.get("asof_date", ""))
            key = (asof, code)
            row_errors = []
            if len(code) != 6 or not code.isdigit(): row_errors.append("invalid_code")
            if len(asof) != 10 or asof[4] != "-" or asof[7] != "-": row_errors.append("invalid_asof_date")
            if key in seen: row_errors.append("duplicate_key")
            seen.add(key)
            for field in ("float_shares", "total_shares"):
                value = row.get(field)
                if value is None or value == 0:
                    if field == "float_shares": missing_float += 1
                    else: missing_total += 1
                if value is not None:
                    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                        row_errors.append(f"invalid_{field}")
                    elif float(value) < 0:
                        row_errors.append(f"negative_{field}")
                    else:
                        ranges[field][0] = min(ranges[field][0], float(value))
                        ranges[field][1] = max(ranges[field][1], float(value))
            if row.get("float_shares") is not None and row.get("total_shares") is not None and row["float_shares"] > row["total_shares"]:
                row_errors.append("float_above_total")
            industry = row.get("industry")
            if industry is None: missing_industry += 1
            if industry is not None and not isinstance(industry, (str, list)):
                row_errors.append("invalid_industry_type")
            if row_errors:
                for error in row_errors: errors[error] += 1
            else:
                valid += 1
    for field, bounds in ranges.items():
        if bounds[0] == math.inf: ranges[field] = None
    completeness = {"float_shares_missing_or_zero": missing_float,
                    "total_shares_missing_or_zero": missing_total,
                    "industry_missing": missing_industry}
    return {"file": str(path), "rows": rows, "valid_rows": valid,
            "invalid_rows": rows - valid, "error_counts": dict(errors),
            "duplicate_keys": errors["duplicate_key"], "ranges": ranges,
            "completeness": completeness,
            "structural_passed": not errors,
            "usable_for_complete_exposure": not errors and not any(completeness.values()),
            "passed": not errors}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = validate(a.snapshot)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
