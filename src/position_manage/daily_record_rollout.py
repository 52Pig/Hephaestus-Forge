"""Convert validated daily records into the immutable PPO rollout object."""
from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np

from src.position_manage.hierarchical_rollout import DailyTransition, HierarchicalRollout


def _log_prob(record: Mapping[str, Any], key: str) -> float | None:
    value = record.get(key)
    if value is None:
        return None
    if key == "high_action_prob":
        return float(value["joint_log_prob"])
    return float(value["old_log_prob"])


def transition_from_daily_record(record: Mapping[str, Any]) -> DailyTransition:
    """Build one transition without inferring features or critic inputs.

    Producers must persist critic inputs in ``training_metadata.critic_inputs``
    when they intend to train centralized critics.  The adapter preserves all
    remaining fields under ``metadata`` for audit and replay.
    """
    trace = record.get("training_trace") or {}
    metadata = dict(record.get("training_metadata") or {})
    if "critic_inputs" not in metadata and "critic_inputs" in record:
        metadata["critic_inputs"] = record["critic_inputs"]
    metadata["daily_record"] = dict(record)
    return DailyTransition(
        decision_id=str(record["decision_id"]),
        trade_date=str(record["trade_date"]),
        state=record.get("low_state_ref", record["low_state_hash"]),
        high_action=record.get("high_action"),
        high_log_prob=_log_prob(record, "high_action_prob"),
        low_action=record["low_action_post_projection"],
        low_log_prob=_log_prob(record, "low_action_prob"),
        reward=float(record["reward_total"]),
        next_state=record.get("actual_positions_after", {}),
        terminated=bool(record["option_rollout"]["is_terminal"]),
        option_id=str(record["option_rollout"]["option_id"]),
        option_step=int(record["option_rollout"]["step_index"]),
        option_duration=int(record["option_rollout"]["planned_duration_trading_days"]),
        metadata=metadata,
        high_value=metadata.get("high_value"),
        low_value=metadata.get("low_value"),
        high_action_mask=metadata.get("high_action_mask"),
        low_action_mask=metadata.get("low_action_mask"),
        policy_version=str(record["data_lineage"]["low_policy_version"]),
    )


def rollout_from_daily_records(records: Iterable[Mapping[str, Any]], *, seed: int | None = None,
                               gamma: float = 1.0, gae_lambda: float = .95) -> HierarchicalRollout:
    rows = list(records)
    if not rows:
        raise ValueError("cannot build an empty rollout")
    seeds = {int(row["data_lineage"]["rollout_seed"]) for row in rows}
    if seed is None:
        if len(seeds) != 1:
            raise ValueError("records contain mixed rollout seeds")
        seed = next(iter(seeds))
    elif any(int(row["data_lineage"]["rollout_seed"]) != seed for row in rows):
        raise ValueError("explicit rollout seed differs from a daily record")
    policies = {str(row["data_lineage"]["low_policy_version"]) for row in rows}
    if len(policies) != 1:
        raise ValueError("records contain mixed low-level policy versions")
    rollout = HierarchicalRollout(seed=seed, gamma=gamma, gae_lambda=gae_lambda)
    for row in sorted(rows, key=lambda item: (item["trade_date"], item["decision_id"])):
        rollout.add(transition_from_daily_record(row))
    return rollout
