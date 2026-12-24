"""V19 resource-safe audit for the existing v9 binary cache."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ARRAYS = ("stock_id", "log_return", "rank", "momentum", "volume_feat",
          "return_seq", "volume_seq", "tech_scalars")


def audit_cache(cache_dir: Path, sample_dates: int = 5) -> dict:
    right = cache_dir / "right"
    with (cache_dir / "meta.json").open(encoding="utf-8") as fh:
        meta = json.load(fh)
    dates = sorted({p.name.split("_", 1)[0] for p in right.glob("*_stock_id.npy")})
    selected = dates[:sample_dates] + dates[-sample_dates:]
    report = {"cache": str(cache_dir), "meta": meta, "dates": len(dates), "samples": []}
    for date in dict.fromkeys(selected):
        entry = {"date": date, "arrays": {}}
        lengths = set()
        for name in ARRAYS:
            path = right / f"{date}_{name}.npy"
            if not path.exists():
                entry["arrays"][name] = {"missing": True}
                continue
            arr = np.load(path, mmap_mode="r")
            values = np.asarray(arr[: min(len(arr), 2048)])
            finite = np.isfinite(values)
            lengths.add(len(arr))
            entry["arrays"][name] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "zero_ratio": float(np.mean(values == 0)),
                "finite_ratio": float(np.mean(finite)),
            }
        entry["consistent_lengths"] = len(lengths) <= 1
        report["samples"].append(entry)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="recall/top10_exploration/data/binary_cache_train_v9")
    parser.add_argument("--sample-dates", type=int, default=5)
    parser.add_argument("--output", default="artifacts/outputs/v19_data_audit.json")
    args = parser.parse_args()
    report = audit_cache(Path(args.cache_dir), args.sample_dates)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
