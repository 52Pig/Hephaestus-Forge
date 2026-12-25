"""Build one auditable 2.6.0 record from a completed execution step.

This module is deliberately an adapter, not a market-data source.  The caller
must provide PIT policy traces, raw execution output, and ledger snapshots;
missing values are rejected before the record reaches durable storage.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping

from src.position_manage.daily_record_store import DailyRecordStore


def state_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                        ensure_ascii=False, allow_nan=False, default=str)
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PolicyTrace:
    high_action: Mapping[str, str] | None
    high_action_prob: Mapping[str, Any] | None
    eligible_pool: tuple[str, ...]
    exit_target: Mapping[str, float]
    low_action_pre_projection: Mapping[str, Any]
    low_action_prob: Mapping[str, Any]
    low_action_post_projection: Mapping[str, float]
    high_state: Any
    low_state: Any


def _account_fields(snapshot: Mapping[str, Any], suffix: str) -> dict[str, Any]:
    required = {
        "positions", "cash_cny", "available_cash_cny", "frozen_cash_cny",
        "other_assets_cny", "other_liabilities_cny",
    }
    missing = sorted(required - set(snapshot))
    if missing:
        raise ValueError(f"account {suffix} snapshot missing: {', '.join(missing)}")
    return {
        f"actual_positions_{suffix}": snapshot["positions"],
        f"actual_cash_{suffix}": snapshot["cash_cny"],
        f"available_cash_{suffix}": snapshot["available_cash_cny"],
        f"frozen_cash_{suffix}": snapshot["frozen_cash_cny"],
        f"other_assets_{suffix}": snapshot["other_assets_cny"],
        f"other_liabilities_{suffix}": snapshot["other_liabilities_cny"],
    }


def build_daily_record(*, decision_id: str, trade_date: str,
                       decision_time_high: str | None, decision_time_low: str,
                       high_feature_cutoff_time: str | None,
                       low_feature_cutoff_time: str,
                       trace: PolicyTrace,
                       projection_constraints: Mapping[str, Any],
                       execution: Mapping[str, Any],
                       account_before: Mapping[str, Any],
                       account_after: Mapping[str, Any],
                       nav_before: float, nav_before_time: str,
                       nav_reference_before: float, nav_reference_time: str,
                       mark_time: str, data_lineage: Mapping[str, Any],
                       option_rollout: Mapping[str, Any],
                       training_trace: Mapping[str, Any] | None = None,
                       risk_control_events: list[Mapping[str, Any]] | None = None,
                       account_events: list[Mapping[str, Any]] | None = None,
                       deferred: list[Mapping[str, Any]] | None = None,
                       reward_penalty: float = 0.0) -> dict[str, Any]:
    """Construct a record and enforce the action/reward chain at the boundary."""
    if not decision_id or not trade_date or not data_lineage:
        raise ValueError("decision_id, trade_date, and data_lineage are required")
    for key in ("rollout_id", "rollout_seed", "high_policy_version", "low_policy_version"):
        if key not in data_lineage:
            raise ValueError(f"data_lineage missing {key}")
    required_execution = {
        "execution_risk_metrics", "target_positions", "orders", "fills", "unfilled",
        "t1_blocked", "limit_blocked", "nav_after", "reward_nav_return",
        "reward_log_return", "reward_cost_adjusted",
    }
    missing = sorted(required_execution - set(execution))
    if missing:
        raise ValueError(f"execution result missing: {', '.join(missing)}")
    if trace.low_action_prob.get("action_basis") != "low_action_post_projection.weights":
        raise ValueError("low action probability must describe post-projection weights")
    if tuple(trace.eligible_pool) != tuple(sorted(set(trace.eligible_pool))):
        raise ValueError("eligible_pool must be a sorted unique symbol tuple")
    record: dict[str, Any] = {
        "schema_version": "2.6.0", "decision_id": decision_id, "trade_date": trade_date,
        "decision_time_high": decision_time_high, "decision_time_low": decision_time_low,
        "high_state_hash": None if trace.high_state is None else state_hash(trace.high_state),
        "high_feature_cutoff_time": high_feature_cutoff_time,
        "high_action": trace.high_action, "high_action_prob": trace.high_action_prob,
        "eligible_pool": list(trace.eligible_pool), "exit_target": dict(trace.exit_target),
        "low_state_hash": state_hash(trace.low_state), "low_feature_cutoff_time": low_feature_cutoff_time,
        "low_action_pre_projection": dict(trace.low_action_pre_projection),
        "low_action_prob": dict(trace.low_action_prob),
        "projection_constraints": dict(projection_constraints),
        "execution_risk_metrics": execution["execution_risk_metrics"],
        "risk_control_events": list(risk_control_events or []),
        "low_action_post_projection": dict(trace.low_action_post_projection),
        "target_positions": execution["target_positions"], "orders": execution["orders"],
        "fills": execution["fills"], "unfilled": execution["unfilled"],
        "deferred": list(deferred or []), "t1_blocked": execution["t1_blocked"],
        "limit_blocked": execution["limit_blocked"],
        "account_events": list(account_events or []), "data_lineage": dict(data_lineage),
        "nav_after": execution["nav_after"], "nav_before": nav_before,
        "nav_before_time": nav_before_time, "nav_reference_before": nav_reference_before,
        "nav_reference_time": nav_reference_time, "mark_time": mark_time,
        "reward_nav_return": execution["reward_nav_return"],
        "reward_log_return": execution["reward_log_return"],
        "reward_cost_adjusted": execution["reward_cost_adjusted"],
        "reward_penalty": float(reward_penalty),
        "reward_total": float(execution["reward_cost_adjusted"]) + float(reward_penalty),
        "option_rollout": dict(option_rollout), "training_trace": training_trace,
    }
    record.update(_account_fields(account_before, "before"))
    record.update(_account_fields(account_after, "after"))
    return record


class ProductionEpisode:
    """Append-only episode facade used by live, replay, and training runners."""

    def __init__(self, store: DailyRecordStore, *, rollout_id: str, rollout_seed: int,
                 high_policy_version: str, low_policy_version: str):
        self.store = store
        self.identity = (rollout_id, int(rollout_seed), high_policy_version, low_policy_version)
        self._dates: list[str] = []

    def append(self, record: Mapping[str, Any]) -> bool:
        lineage = record.get("data_lineage", {})
        current = (lineage.get("rollout_id"), int(lineage.get("rollout_seed", -1)),
                   lineage.get("high_policy_version"), lineage.get("low_policy_version"))
        if current != self.identity:
            raise ValueError("record identity does not match production episode")
        date = str(record["trade_date"])
        if self._dates and date < self._dates[-1]:
            raise ValueError("episode records must be chronological")
        accepted = self.store.append(record)
        if accepted:
            self._dates.append(date)
        return accepted
