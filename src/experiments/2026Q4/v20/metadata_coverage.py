"""Audit dated metadata coverage without backfilling snapshots into history."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


def load_snapshot_dates(directory: Path) -> list[str]:
    manifest = directory / "manifest.json"
    if not manifest.exists():
        return []
    return sorted(item["asof_date"] for item in json.loads(manifest.read_text(encoding="utf-8")).get("snapshots", []))


def inspect(feature_dir: Path, metadata_dir: Path, start_year=2017, end_year=2025) -> dict:
    files = sorted(feature_dir.glob("*.jsonl"))
    sample = json.loads(next(files[0].open(encoding="utf-8"))) if files else {}
    feature_keys = sorted(sample.get("features", {}).keys())
    has_sector = bool(sample.get("features", {}).get("sectors"))
    dates = load_snapshot_dates(metadata_dir)
    historical_dates = [date for date in dates if start_year <= int(date[:4]) <= end_year]
    return {
        "feature_files": len(files), "feature_count": len(feature_keys),
        "has_sector_feature": has_sector, "metadata_snapshot_dates": dates,
        "historical_metadata_dates": historical_dates,
        "coverage_warning": "no dated metadata snapshots cover 2017-2025" if not historical_dates else None,
        "safe_for_historical_join": bool(historical_dates),
        "static_snapshot_must_not_backfill": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-dir", type=Path, default=Path("D:/tool/dataset/feature_data"))
    parser.add_argument("--metadata-dir", type=Path, default=Path("D:/tool/dataset/a_share_metadata"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = inspect(args.feature_dir, args.metadata_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
