"""Strict CSV daily-bar loader with an explicit quarantine boundary.

The loader is intentionally separate from the Stage 0 inventory.  Inventory
counts problems; this module prevents malformed rows from entering a feature
or execution pipeline.  A rejected row is never converted to a zero or
silently dropped: it is retained in a deterministic quarantine report with
the source hash, file, row number, and validation reason.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping, Optional

from .market_data_contract import MarketDataContractError, RawMarketBar, normalize_raw_bar


def _canonical_date(value: Any) -> str:
    text = str(value).strip()
    if re.fullmatch(r"\d{8}", text):
        return datetime.strptime(text, "%Y%m%d").date().isoformat()
    return date.fromisoformat(text).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


@dataclass(frozen=True)
class QuarantinedBar:
    source_file: str
    source_hash: str
    row_number: int
    symbol: str
    trade_date: str
    reason: str
    raw_row: Mapping[str, Any]


@dataclass(frozen=True)
class DailyBarLoadResult:
    source_file: str
    source_hash: str
    symbol: str
    bars: tuple[RawMarketBar, ...]
    quarantined: tuple[QuarantinedBar, ...]
    header: tuple[str, ...]

    @property
    def status(self) -> str:
        return "PASS" if not self.quarantined else "QUARANTINED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "source_hash": self.source_hash,
            "symbol": self.symbol,
            "status": self.status,
            "bar_count": len(self.bars),
            "quarantine_count": len(self.quarantined),
            "header": list(self.header),
            "quarantined": [asdict(item) for item in self.quarantined],
        }

    def require_clean(self) -> tuple[RawMarketBar, ...]:
        """Return bars only when this source has no quarantined row."""
        if self.quarantined:
            first = self.quarantined[0]
            raise MarketDataContractError(
                f"daily bar source has {len(self.quarantined)} quarantined row(s); "
                f"first at {first.source_file}:{first.row_number}: {first.reason}")
        return self.bars


def load_daily_bar_csv(
    path: str | Path,
    *,
    symbol: str,
    source: str = "csv_data",
    strict: bool = False,
) -> DailyBarLoadResult:
    """Load one raw daily-bar CSV and quarantine malformed rows.

    ``symbol`` is required because a six-digit filename does not identify the
    exchange.  The function never uses ``adj_factor`` for execution fields.
    With ``strict=True`` the first rejected row raises instead of returning a
    partial result; production training preparation should use the default and
    fail the period if any quarantine is non-empty.
    """
    path = Path(path)
    if not symbol or not source:
        raise ValueError("symbol and source are required")
    symbol = str(symbol).upper()
    if not re.fullmatch(r"\d{6}\.(?:SH|SZ|BJ)", symbol):
        raise ValueError("symbol must be exchange-qualified, e.g. 000001.SZ")
    if not path.is_file():
        raise FileNotFoundError(path)
    source_hash = _sha256(path)
    bars: list[RawMarketBar] = []
    quarantined: list[QuarantinedBar] = []
    seen_dates: set[str] = set()
    previous_date: Optional[str] = None
    header: tuple[str, ...] = tuple()
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            header = tuple(reader.fieldnames or ())
            required = {"date", "open", "high", "low", "close", "volume", "amount"}
            missing = sorted(required - set(header))
            if missing:
                reason = "missing required columns: " + ",".join(missing)
                if strict:
                    raise MarketDataContractError(reason)
                quarantined.append(QuarantinedBar(
                    source_file=str(path), source_hash=source_hash, row_number=1,
                    symbol=symbol, trade_date="", reason=reason, raw_row={},
                ))
                return DailyBarLoadResult(
                    source_file=str(path), source_hash=source_hash, symbol=symbol,
                    bars=tuple(), quarantined=tuple(quarantined), header=header,
                )
            for row_number, row in enumerate(reader, 2):
                raw = dict(row)
                trade_date = str(row.get("date", ""))
                try:
                    canonical = _canonical_date(trade_date)
                    if canonical in seen_dates:
                        raise MarketDataContractError("duplicate trade_date in symbol file")
                    if previous_date is not None and canonical < previous_date:
                        raise MarketDataContractError("trade_date is not monotonic in symbol file")
                    seen_dates.add(canonical)
                    previous_date = canonical
                    bar = normalize_raw_bar(
                        row, symbol=symbol, trade_date=trade_date, source=source,
                    )
                    bars.append(bar)
                except (MarketDataContractError, TypeError, ValueError) as exc:
                    item = QuarantinedBar(
                        source_file=str(path), source_hash=source_hash,
                        row_number=row_number, symbol=symbol,
                        trade_date=trade_date, reason=str(exc), raw_row=raw,
                    )
                    if strict:
                        raise MarketDataContractError(
                            f"{path}:{row_number}: {item.reason}") from exc
                    quarantined.append(item)
    except (OSError, UnicodeError, csv.Error) as exc:
        if strict:
            raise MarketDataContractError(f"{path}: unreadable CSV: {exc}") from exc
        quarantined.append(QuarantinedBar(
            source_file=str(path), source_hash=source_hash, row_number=0,
            symbol=symbol, trade_date="", reason=f"unreadable CSV: {exc}", raw_row={},
        ))
        header = tuple()
    return DailyBarLoadResult(
        source_file=str(path), source_hash=source_hash, symbol=symbol,
        bars=tuple(bars), quarantined=tuple(quarantined), header=tuple(header),
    )


def write_quarantine_report(result: DailyBarLoadResult, path: str | Path) -> None:
    """Atomically write a JSON report suitable for audit/replay metadata."""
    destination = Path(path)
    if destination.resolve() == Path(result.source_file).resolve():
        raise ValueError("quarantine report path must not overwrite its source CSV")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--symbol", required=True, help="Exchange-qualified symbol, e.g. 000001.SZ")
    parser.add_argument("--source", default="csv_data")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    result = load_daily_bar_csv(args.csv_path, symbol=args.symbol, source=args.source)
    write_quarantine_report(result, args.report)
    print(json.dumps({
        "status": result.status,
        "bar_count": len(result.bars),
        "quarantine_count": len(result.quarantined),
        "source_hash": result.source_hash,
        "report": str(args.report),
    }, ensure_ascii=False))
    return 0 if not result.quarantined else 2


if __name__ == "__main__":
    raise SystemExit(main())

