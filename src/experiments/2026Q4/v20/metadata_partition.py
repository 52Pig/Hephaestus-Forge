"""Manage one plain JSONL metadata file per trading date."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def partition(source: Path, output_dir: Path) -> dict:
    counts = {}
    for line in source.open(encoding="utf-8"):
        row = json.loads(line)
        date = str(row["asof_date"]).replace("-", "")
        target = output_dir / date[:4] / f"metadata_{date}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[date] = counts.get(date, 0) + 1
    return counts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("D:/tool/dataset/a_share_metadata"))
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    result = partition(a.source, a.output_dir)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps({"dates": result}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
