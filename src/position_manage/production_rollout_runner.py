"""Production-facing boundary between execution records and PPO training.

The runner deliberately accepts complete 2.6.0 records rather than raw market
bars.  Data construction and execution remain owned by the audited snapshot
and Atropos adapters; this class enforces episode-level consistency and makes
restart/resume deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from src.position_manage.daily_record_rollout import rollout_from_daily_records
from src.position_manage.daily_record_store import DailyRecordStore


@dataclass(frozen=True)
class EpisodeIdentity:
    rollout_id: str
    rollout_seed: int
    low_policy_version: str
    high_policy_version: str


class ProductionRolloutRunner:
    def __init__(self, store: DailyRecordStore):
        self.store = store

    @staticmethod
    def identity(record: Mapping[str, Any]) -> EpisodeIdentity:
        lineage = record["data_lineage"]
        return EpisodeIdentity(
            rollout_id=str(lineage["rollout_id"]),
            rollout_seed=int(lineage["rollout_seed"]),
            low_policy_version=str(lineage["low_policy_version"]),
            high_policy_version=str(lineage["high_policy_version"]),
        )

    def ingest(self, records: Iterable[Mapping[str, Any]]) -> int:
        rows = list(records)
        if not rows:
            return 0
        first = self.identity(rows[0])
        dates: list[str] = []
        for row in rows:
            current = self.identity(row)
            if current != first:
                raise ValueError("an episode cannot mix rollout IDs, seeds, or policy versions")
            dates.append(str(row["trade_date"]))
        if dates != sorted(dates) or len(set(row["decision_id"] for row in rows)) != len(rows):
            raise ValueError("episode records must have unique decision IDs in chronological order")
        return self.store.extend(rows)

    def records(self, rollout_id: str | None = None) -> list[dict[str, Any]]:
        rows = list(self.store.records())
        if rollout_id is None:
            return rows
        return [row for row in rows if row["data_lineage"]["rollout_id"] == rollout_id]

    def resume(self, rollout_id: str, *, gamma: float = 1.0,
               gae_lambda: float = .95):
        rows = self.records(rollout_id)
        if not rows:
            raise ValueError(f"no records for rollout: {rollout_id}")
        return rollout_from_daily_records(rows, gamma=gamma, gae_lambda=gae_lambda)
