"""Point-in-time security metadata loader for historical A-share snapshots.

The source JSONL files contain six-digit codes and may contain empty industry
labels.  This adapter makes the exchange mapping and ST parser versioned,
rejects future source updates, and quarantines incomplete rows instead of
silently treating them as ordinary securities.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping


ST_RULE_VERSION = "prefix_st_v1"
_SZ_PREFIXES = ("000", "001", "002", "003", "300", "301", "302", "303")
_SH_PREFIXES = ("600", "601", "603", "605", "688", "689")
_BJ_PREFIXES = ("430", "440", "830", "831", "832", "833", "834", "835",
                "836", "837", "838", "839", "870", "871", "872", "873",
                "874", "875", "876", "878", "889")


def normalize_symbol(code: Any) -> str:
    text = str(code).strip().upper()
    if re.fullmatch(r"\d{6}\.(?:SH|SZ|BJ)", text):
        return text
    if not re.fullmatch(r"\d{6}", text):
        raise ValueError("security code must be six digits or exchange-qualified")
    if text.startswith(_SZ_PREFIXES):
        exchange = "SZ"
    elif text.startswith(_SH_PREFIXES):
        exchange = "SH"
    elif text.startswith(_BJ_PREFIXES):
        exchange = "BJ"
    else:
        raise ValueError("cannot infer exchange for security code")
    return f"{text}.{exchange}"


def parse_st_name(name: Any, *, rule_version: str = ST_RULE_VERSION) -> bool:
    if rule_version != ST_RULE_VERSION:
        raise ValueError("unsupported ST rule version")
    text = str(name).strip().upper()
    return bool(re.match(r"^(?:\*?ST|SST|S\*ST)", text))


def _iso_date(value: Any, field: str) -> str:
    text = str(value).strip()
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError as exc:
        raise ValueError(f"{field} must be YYYY-MM-DD") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


@dataclass(frozen=True)
class PITMetadataRow:
    symbol: str
    code: str
    name: str
    industry: str
    is_st: bool
    asof_date: str
    source_update_date: str
    source: str
    st_rule_version: str = ST_RULE_VERSION


@dataclass(frozen=True)
class MetadataQuarantine:
    source_file: str
    source_hash: str
    row_number: int
    reason: str
    raw_row: Mapping[str, Any]


@dataclass(frozen=True)
class PITMetadataLoadResult:
    source_file: str
    source_hash: str
    requested_date: str
    rows: tuple[PITMetadataRow, ...]
    quarantined: tuple[MetadataQuarantine, ...]

    @property
    def status(self) -> str:
        return "PASS" if not self.quarantined else "QUARANTINED"

    def require_complete(self) -> tuple[PITMetadataRow, ...]:
        if self.quarantined:
            raise ValueError(f"PIT metadata has {len(self.quarantined)} quarantined row(s)")
        return self.rows

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "source_hash": self.source_hash,
            "requested_date": self.requested_date,
            "status": self.status,
            "row_count": len(self.rows),
            "quarantine_count": len(self.quarantined),
            "rows": [asdict(row) for row in self.rows],
            "quarantined": [asdict(row) for row in self.quarantined],
        }


def load_pit_metadata_jsonl(
    path: str | Path,
    *,
    as_of_date: str | date,
    st_rule_version: str = ST_RULE_VERSION,
    strict: bool = False,
) -> PITMetadataLoadResult:
    """Load one historical metadata snapshot without future leakage."""
    path = Path(path)
    requested = _iso_date(as_of_date, "as_of_date")
    if not path.is_file():
        raise FileNotFoundError(path)
    source_hash = _sha256(path)
    rows: list[PITMetadataRow] = []
    quarantined: list[MetadataQuarantine] = []
    seen: set[str] = set()

    def reject(row_number: int, reason: str, raw: Mapping[str, Any]) -> None:
        item = MetadataQuarantine(str(path), source_hash, row_number, reason, dict(raw))
        if strict:
            raise ValueError(f"{path}:{row_number}: {reason}")
        quarantined.append(item)

    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            for row_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                raw: Any = {}
                try:
                    raw = json.loads(line)
                    if not isinstance(raw, Mapping):
                        raise ValueError("metadata row must be an object")
                    if str(raw.get("asof_date", "")).strip() != requested:
                        raise ValueError("row asof_date differs from requested date")
                    symbol = normalize_symbol(raw.get("code"))
                    if symbol in seen:
                        raise ValueError("duplicate security code in snapshot")
                    name = str(raw.get("name", "")).strip()
                    if not name:
                        raise ValueError("security name is required")
                    industry = str(raw.get("industry", "")).strip()
                    if not industry:
                        raise ValueError("industry is missing")
                    source_update = _iso_date(raw.get("source_update_date"), "source_update_date")
                    if source_update > requested:
                        raise ValueError("source_update_date is after requested date")
                    source = str(raw.get("source", "")).strip()
                    if not source:
                        raise ValueError("metadata source is required")
                    rows.append(PITMetadataRow(
                        symbol=symbol, code=symbol[:6], name=name, industry=industry,
                        is_st=parse_st_name(name, rule_version=st_rule_version),
                        asof_date=requested, source_update_date=source_update,
                        source=source, st_rule_version=st_rule_version,
                    ))
                    seen.add(symbol)
                except (TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
                    reject(row_number, str(exc), raw if isinstance(raw, Mapping) else {})
    except (OSError, UnicodeError) as exc:
        reject(0, f"unreadable JSONL: {exc}", {})
    rows.sort(key=lambda row: row.symbol)
    return PITMetadataLoadResult(str(path), source_hash, requested, tuple(rows), tuple(quarantined))


def write_metadata_report(result: PITMetadataLoadResult, path: str | Path) -> None:
    """Atomically write an auditable result without risking source overwrite."""
    destination = Path(path)
    if destination.resolve() == Path(result.source_file).resolve():
        raise ValueError("metadata report path must not overwrite its source JSONL")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl_path", type=Path)
    parser.add_argument("--as-of-date", required=True)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    result = load_pit_metadata_jsonl(args.jsonl_path, as_of_date=args.as_of_date, strict=args.strict)
    write_metadata_report(result, args.report)
    print(json.dumps({"status": result.status, "row_count": len(result.rows),
                      "quarantine_count": len(result.quarantined), "source_hash": result.source_hash}, ensure_ascii=False))
    return 0 if not result.quarantined else 2


if __name__ == "__main__":
    raise SystemExit(main())
