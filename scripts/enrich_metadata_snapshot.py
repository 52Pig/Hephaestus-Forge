"""Enrich a plain metadata JSONL snapshot with stock_pools.json fields."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def normalize(code: str) -> str:
    text = str(code).lower()
    for prefix in ("sh", "sz", "bj"):
        if text.startswith(prefix):
            text = text[2:]
            break
    return text.split(".")[0].zfill(6)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--stock-pool", type=Path, default=Path("D:/tool/dataset/stock_pools.json"))
    a = p.parse_args()
    pool = json.loads(a.stock_pool.read_text(encoding="utf-8"))
    rows = []
    matched = 0
    for line in a.snapshot.open(encoding="utf-8"):
        row = json.loads(line)
        normalized_code = normalize(row["code"])
        row["code"] = normalized_code
        local = pool.get(normalized_code) or {}
        if local:
            matched += 1
            row["float_shares"] = row["float_shares"] or local.get("FloatVolume")
            row["total_shares"] = row["total_shares"] or local.get("TotalVolume")
            row["industry"] = row["industry"] or local.get("xt_bk")
            row["metadata_quality"] = "static_stock_pool_snapshot"
        else:
            row["metadata_quality"] = "market_snapshot_only"
        rows.append(row)
    with a.snapshot.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), "matched_stock_pool": matched,
                      "coverage": matched / max(1, len(rows))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
