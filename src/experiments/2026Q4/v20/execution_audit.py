"""Audits execution feed rows before expensive portfolio runs."""
from __future__ import annotations

import json
from pathlib import Path


def audit_feed(path: Path, max_days: int | None = None) -> dict:
    days = rows = invalid_bars = suspended_bars = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            raw = json.loads(line)
            days += 1
            for bar in raw.get("bars", {}).values():
                rows += 1
                if bar.get("suspended", False):
                    suspended_bars += 1
                if bar.get("open", 0) <= 0 or bar.get("close", 0) <= 0:
                    invalid_bars += 1
            if max_days and days >= max_days:
                break
    return {"days": days, "bars": rows, "suspended_bars": suspended_bars,
            "invalid_price_bars": invalid_bars,
            "valid": invalid_bars == 0}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("feed", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_feed(args.feed), ensure_ascii=False, indent=2))
