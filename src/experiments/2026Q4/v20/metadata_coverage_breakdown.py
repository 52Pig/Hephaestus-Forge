"""Break down metadata gaps by board and produce a strict usable-code list."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = [json.loads(line) for line in a.snapshot.open(encoding="utf-8")]
    missing = [row for row in rows if not row.get("industry") or not row.get("float_shares") or not row.get("total_shares")]
    usable = [row["code"] for row in rows if row.get("industry") and row.get("float_shares") and row.get("total_shares")]
    result = {"rows": len(rows), "usable_rows": len(usable),
              "usable_ratio": len(usable) / max(1, len(rows)),
              "missing_by_prefix": dict(Counter(row["code"][:3] for row in missing)),
              "usable_codes_file": str(a.output.with_name("usable_codes.json")),
              "warning": "usable subset excludes boards/codes without dated metadata"}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(result["usable_codes_file"]).write_text(json.dumps(usable, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
