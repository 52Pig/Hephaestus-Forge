"""Create a resumable per-trading-day metadata download worklist."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def valid_snapshot(path: Path, asof_date: str) -> bool:
    """Only skip files that are complete, well-formed, and date-consistent."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    normalized_date = asof_date.replace("-", "")
    expected_date = f"{normalized_date[:4]}-{normalized_date[4:6]}-{normalized_date[6:]}"
    seen = set()
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                code = str(row.get("code", ""))
                if row.get("asof_date") != expected_date or not re.fullmatch(r"\d{6}", code):
                    return False
                if code in seen:
                    return False
                seen.add(code)
        return bool(seen)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dates", type=Path, required=True)
    p.add_argument("--metadata-dir", type=Path, default=Path("D:/tool/dataset/a_share_metadata"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    dates = json.loads(a.dates.read_text(encoding="utf-8"))["dates"]
    items = []
    for date in dates:
        compact = date.replace("-", "")
        path = a.metadata_dir / compact[:4] / f"metadata_{compact}.jsonl"
        items.append({"asof_date": date, "path": str(path),
                      "status": "complete" if valid_snapshot(path, date) else "pending"})
    result = {"count": len(items), "complete": sum(x["status"] == "complete" for x in items),
              "pending": sum(x["status"] == "pending" for x in items), "items": items}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("count", "complete", "pending")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
