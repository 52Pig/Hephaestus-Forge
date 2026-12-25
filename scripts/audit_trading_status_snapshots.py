"""Audit explicit PIT trading-status snapshots and fail on any bad file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.common.trading_status import load_status_snapshot


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = []
    failed = False
    for path in args.paths:
        try:
            rows = load_status_snapshot(path)
            reports.append({"path": str(path), "status": "PASS", "row_count": len(rows),
                            "trade_dates": sorted({row.trade_date for row in rows})})
        except (OSError, UnicodeError, ValueError, TypeError) as exc:
            failed = True
            reports.append({"path": str(path), "status": "FAIL", "error": str(exc)})
    payload = {"audit_kind": "explicit_pit_trading_status", "status": "FAIL" if failed else "PASS",
               "files": reports}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
