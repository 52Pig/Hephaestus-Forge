"""Audit feature dates and label fields against execution dates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def audit(feature_dir: Path, execution_dir: Path) -> dict:
    feature_dates = set()
    sample = None
    for path in sorted(feature_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            first = next(stream, None)
        if not first:
            continue
        row = json.loads(first)
        sample = sample or row
        if row.get("date"):
            feature_dates.add(str(row["date"])[:10].replace("-", ""))
    execution_dates = set()
    for path in sorted(execution_dir.glob("execution_*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    execution_dates.add(json.loads(line)["signal_date"].replace("-", "")[:8])
    targets = sorted((sample or {}).get("targets", {}).keys())
    future_like = [name for name in targets if any(token in name.lower() for token in ("future", "forward", "horizon", "next"))]
    return {"feature_dates": len(feature_dates), "execution_signal_dates": len(execution_dates),
            "overlap_dates": len(feature_dates & execution_dates),
            "feature_date_min": min(feature_dates) if feature_dates else None,
            "feature_date_max": max(feature_dates) if feature_dates else None,
            "target_fields": targets, "future_like_target_fields": future_like,
            "safe_to_join": bool(feature_dates & execution_dates) and not future_like}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--feature-dir", type=Path, default=Path("D:/tool/dataset/feature_data"))
    p.add_argument("--execution-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = audit(a.feature_dir, a.execution_dir)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
