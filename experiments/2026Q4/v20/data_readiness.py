"""Inspect whether a feed can support each V20 validation task."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def inspect(path: Path, years=range(2017, 2026), feature_dir: Path | None = None) -> dict:
    files = [path / f"execution_{year}.jsonl" for year in years]
    available = [file for file in files if file.exists()]
    if not available:
        raise FileNotFoundError(f"no execution feeds under {path}")
    with available[0].open(encoding="utf-8") as stream:
        row = json.loads(next(stream))
    bar = next(iter(row.get("bars", {}).values()), {})
    keys = set(row) | set(bar)
    feature_info = {"available": False, "feature_count": 0, "has_sectors": False,
                    "has_targets": False, "sample_file": None}
    if feature_dir:
        samples = sorted(feature_dir.glob("*.jsonl"))
        if samples:
            with samples[0].open(encoding="utf-8") as stream:
                sample = json.loads(next(stream))
            feature_info = {"available": True,
                            "feature_count": len(sample.get("features", {})),
                            "has_sectors": bool(sample.get("features", {}).get("sectors")),
                            "has_targets": bool(sample.get("targets")),
                            "sample_file": str(samples[0])}
    statuses = {
        "execution_audit": True,
        "industry_exposure": "industry" in keys,
        "market_cap_exposure": "market_cap" in keys,
        "factor_exposure": feature_info["available"] and feature_info["feature_count"] > 0,
        "post_2025_holdout": (path / "execution_2026.jsonl").exists(),
        "paper_trading": False,
        "mlp_training": feature_info["available"] and feature_info["has_targets"],
    }
    return {"feed_dir": str(path), "feature_dir": str(feature_dir) if feature_dir else None,
            "feature_info": feature_info,
            "years_found": [int(f.stem.split("_")[-1]) for f in available],
            "fields": sorted(keys), "statuses": statuses,
            "ready_for_all_tasks": all(statuses.values())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path)
    args = parser.parse_args()
    result = inspect(args.execution_dir, feature_dir=args.feature_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
