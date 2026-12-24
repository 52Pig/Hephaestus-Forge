"""Download dated A-share metadata snapshots into compressed JSONL.

The source timestamp is stored with every row. Snapshot APIs are never expanded
backwards into historical dates; callers must treat them as point-in-time data.
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path


def normalize_code(value: object) -> str:
    text = str(value).split(".")[0].zfill(6)
    return text


def download_snapshot(output_dir: Path, asof: str | None = None,
                      stock_pool_path: Path | None = None) -> int:
    import akshare as ak
    asof = asof or date.today().isoformat()
    today = date.today().isoformat()
    if asof != today:
        raise ValueError(
            f"current snapshot APIs cannot be stored as historical date {asof}; "
            "use a source with point-in-time history"
        )
    retrieved = datetime.now(timezone.utc).isoformat()
    source = "akshare.stock_zh_a_spot_em"
    try:
        frame = ak.stock_zh_a_spot_em()
    except Exception:
        frame = ak.stock_zh_a_spot()
        source = "akshare.stock_zh_a_spot"
    columns = {str(c): c for c in frame.columns}
    def col(*names):
        return next((columns[n] for n in names if n in columns), None)
    code_col, name_col = col("代码"), col("名称")
    float_col, total_col, industry_col = col("流通股", "流通股本"), col("总股本"), col("行业")
    pool = {}
    if stock_pool_path and stock_pool_path.exists():
        pool = json.loads(stock_pool_path.read_text(encoding="utf-8"))
    if not code_col:
        raise RuntimeError(f"missing code column; columns={list(frame.columns)}")
    rows = []
    for _, item in frame.iterrows():
        code = normalize_code(item[code_col])
        local = pool.get(code) or pool.get(code + ".SH") or pool.get(code + ".SZ") or {}
        sectors = local.get("xt_bk") or []
        rows.append((asof, code,
                     str(item[name_col]) if name_col else None,
                     float(item[float_col]) if float_col and item[float_col] == item[float_col] else local.get("FloatVolume"),
                     float(item[total_col]) if total_col and item[total_col] == item[total_col] else local.get("TotalVolume"),
                     str(item[industry_col]) if industry_col else (json.dumps(sectors, ensure_ascii=False) if sectors else None),
                     source, retrieved))
    output_dir.mkdir(parents=True, exist_ok=True)
    compact_date = asof.replace("-", "")
    snapshot_path = output_dir / compact_date[:4] / f"metadata_{compact_date}.jsonl"
    if snapshot_path.exists():
        raise FileExistsError(f"snapshot already exists: {snapshot_path}")
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    with snapshot_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps({"asof_date": row[0], "code": row[1], "name": row[2],
                                     "float_shares": row[3], "total_shares": row[4],
                                     "industry": row[5], "source": row[6],
                                     "retrieved_at": row[7]}, ensure_ascii=False) + "\n")
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"snapshots": []}
    manifest["snapshots"] = [item for item in manifest["snapshots"] if item["asof_date"] != asof]
    manifest["snapshots"].append({"asof_date": asof, "path": str(snapshot_path.relative_to(output_dir)), "rows": len(rows),
                                  "source": source, "retrieved_at": retrieved,
                                  "columns": [str(c) for c in frame.columns]})
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("D:/tool/dataset/a_share_metadata"))
    parser.add_argument("--asof-date")
    parser.add_argument("--stock-pool", type=Path, default=Path("D:/tool/dataset/stock_pools.json"))
    args = parser.parse_args()
    try:
        count = download_snapshot(args.output, args.asof_date, args.stock_pool)
    except Exception as exc:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "download_errors.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"retrieved_at": datetime.now(timezone.utc).isoformat(), "asof_date": args.asof_date or date.today().isoformat(), "error": str(exc)}, ensure_ascii=False) + "\n")
        raise
    print(json.dumps({"rows": count, "output": str(args.output), "asof_date": args.asof_date or date.today().isoformat()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
