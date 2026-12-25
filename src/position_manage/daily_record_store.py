"""Durable append-only storage for validated 2.6.0 daily records.

The store is intentionally small and filesystem based.  A record is accepted
only after the canonical cross-field validator succeeds.  Re-appending the
same decision is idempotent when its canonical content is identical and is a
hard error when content differs.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from src.position_manage.daily_record_validation import validate


class DailyRecordStore:
    def __init__(self, path: str | os.PathLike[str], *, schema_path: str | os.PathLike[str] | None = None):
        self.path = Path(path)
        self.schema_path = Path(schema_path) if schema_path else Path(__file__).resolve().parents[1] / "schemas" / "rl_daily_record.schema.json"
        self._records: dict[str, tuple[str, dict[str, Any]]] = {}
        self._load()

    @staticmethod
    def _canonical(record: Mapping[str, Any]) -> str:
        return json.dumps(record, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def _digest(cls, record: Mapping[str, Any]) -> str:
        return hashlib.sha256(cls._canonical(record).encode("utf-8")).hexdigest()

    def _load(self) -> None:
        if not self.path.exists():
            return
        schema = json.loads(self.schema_path.read_text(encoding="utf-8"))
        with self.path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    decision_id = record["decision_id"]
                    validate(record, schema)
                except Exception as exc:
                    raise ValueError(f"invalid daily record at line {line_no}: {exc}") from exc
                digest = self._digest(record)
                prior = self._records.get(decision_id)
                if prior and prior[0] != digest:
                    raise ValueError(f"duplicate decision_id with different content: {decision_id}")
                self._records[decision_id] = (digest, record)

    def append(self, record: Mapping[str, Any]) -> bool:
        """Validate and append a record; return False for an identical duplicate."""
        materialized = json.loads(self._canonical(record))
        schema = json.loads(self.schema_path.read_text(encoding="utf-8"))
        validate(materialized, schema)
        decision_id = materialized["decision_id"]
        digest = self._digest(materialized)
        prior = self._records.get(decision_id)
        if prior:
            if prior[0] != digest:
                raise ValueError(f"duplicate decision_id with different content: {decision_id}")
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = self._canonical(materialized) + "\n"
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        self._records[decision_id] = (digest, materialized)
        return True

    def get(self, decision_id: str) -> dict[str, Any] | None:
        item = self._records.get(decision_id)
        return None if item is None else json.loads(self._canonical(item[1]))

    def __len__(self) -> int:
        return len(self._records)

    def records(self) -> Iterator[dict[str, Any]]:
        for _, record in sorted(self._records.values(), key=lambda item: (item[1]["trade_date"], item[1]["decision_id"])):
            yield json.loads(self._canonical(record))

    def extend(self, records: Iterable[Mapping[str, Any]]) -> int:
        return sum(1 for record in records if self.append(record))
