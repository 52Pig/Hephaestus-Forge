"""Run the strict PIT metadata adapter over every historical JSONL snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.common.pit_metadata import load_pit_metadata_jsonl


def audit_tree(data_root: str | Path) -> dict[str, Any]:
    root = Path(data_root)
    directory = root / "a_share_metadata"
    files = sorted(directory.glob("*/*metadata_*.jsonl")) if directory.exists() else []
    file_results: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    date_counts: Counter[str] = Counter()
    manifest_lines: list[str] = []
    for path in files:
        match = re.search(r"metadata_(\d{8})\.jsonl$", path.name)
        if not match:
            file_results.append({"file": str(path), "status": "INVALID_FILENAME"})
            continue
        requested = datetime.strptime(match.group(1), "%Y%m%d").date().isoformat()
        result = load_pit_metadata_jsonl(path, as_of_date=requested)
        reasons = Counter(item.reason for item in result.quarantined)
        reason_counts.update(reasons)
        date_counts[requested] += 1
        manifest_lines.append(f"{path.name}\0{result.source_hash}")
        file_results.append({
            "file": str(path),
            "filename_date": requested,
            "source_hash": result.source_hash,
            "status": result.status,
            "accepted_rows": len(result.rows),
            "quarantined_rows": len(result.quarantined),
            "quarantine_reasons": dict(sorted(reasons.items())),
        })
    manifest = hashlib.sha256("\n".join(manifest_lines).encode("utf-8")).hexdigest()
    return {
        "audit_schema_version": "1.0.0",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "audit_kind": "pit_metadata_adapter_inventory_not_stage0_signoff",
        "data_root": str(root.resolve()),
        "path": str(directory),
        "file_count": len(files),
        "snapshot_date_count": len(date_counts),
        "duplicate_filename_dates": sorted(date for date, count in date_counts.items() if count > 1),
        "source_manifest_sha256": manifest,
        "accepted_rows": sum(item.get("accepted_rows", 0) for item in file_results),
        "quarantined_rows": sum(item.get("quarantined_rows", 0) for item in file_results),
        "quarantine_reasons": dict(sorted(reason_counts.items())),
        "files_with_quarantine": sum(item.get("quarantined_rows", 0) > 0 for item in file_results),
        "files": file_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\tool\dataset"))
    parser.add_argument("--json-out", required=True, type=Path)
    args = parser.parse_args()
    report = audit_tree(args.data_root)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "file_count", "snapshot_date_count", "accepted_rows", "quarantined_rows",
        "files_with_quarantine", "source_manifest_sha256",
    )}, ensure_ascii=False))
    return 0 if report["quarantined_rows"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
