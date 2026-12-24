"""Build the exact historical trading-date worklist from execution feeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--execution-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    dates = set()
    for path in sorted(a.execution_dir.glob("execution_*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    dates.add(json.loads(line)["signal_date"][:10])
    result = {"dates": sorted(dates), "count": len(dates),
              "source": str(a.execution_dir),
              "rule": "only dates present in execution feed are valid; holidays excluded"}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"count": len(dates), "first": min(dates), "last": max(dates)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
