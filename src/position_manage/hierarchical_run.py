"""Auditable orchestration for one hierarchical PPO update from durable records.

Market snapshots and evaluator construction stay with the audited data adapter:
daily records contain references and hashes, not enough information to recreate
critic inputs or current-policy action likelihoods by themselves.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from utils.checkpointing import load_checkpoint, save_checkpoint
from src.position_manage.daily_record_rollout import rollout_from_daily_records
from src.position_manage.hierarchical_batch import Evaluator
from src.position_manage.hierarchical_training import (
    CentralizedCriticBatch,
    HierarchicalTrainingCoordinator,
    HierarchicalTrainingResult,
    materialize_critic_batch,
)


CriticBatchProvider = Callable[[Any], CentralizedCriticBatch]


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _finite_tree(value: Any, path: str = "root") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _finite_tree(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _finite_tree(child, f"{path}[{index}]")
    elif isinstance(value, (float, np.floating)) and not np.isfinite(value):
        raise ValueError(f"non-finite training metric at {path}")


def run_hierarchical_update(
    records: Sequence[Mapping[str, Any]],
    *,
    coordinator: HierarchicalTrainingCoordinator,
    low_evaluator: Evaluator,
    high_evaluator: Evaluator,
    metadata: Mapping[str, Any],
    audit_path: str | Path,
    checkpoint_path: str | Path,
    critic_batch_provider: CriticBatchProvider = materialize_critic_batch,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> HierarchicalTrainingResult:
    """Run one immutable rollout update and persist an audit plus resumable state."""
    if not records:
        raise ValueError("training update requires at least one daily record")
    required_metadata = {
        "policy_version", "data_manifest_hash", "feature_manifest_hash",
        "risk_budget_version", "seed", "train_period", "validation_period",
    }
    missing = sorted(required_metadata - set(metadata))
    if missing:
        raise ValueError(f"training metadata missing: {', '.join(missing)}")
    rollout = rollout_from_daily_records(records, seed=int(metadata["seed"]), gamma=gamma,
                                         gae_lambda=gae_lambda)
    versions = {str(record["data_lineage"]["low_policy_version"]) for record in records}
    if len(versions) != 1:
        raise ValueError("mixed low-level policy versions in rollout")
    if versions != {str(metadata["policy_version"])}:
        raise ValueError("training metadata policy_version must match every rollout record")
    high_versions = {str(record["data_lineage"]["high_policy_version"]) for record in records}
    if len(high_versions) != 1:
        raise ValueError("mixed high-level policy versions in rollout")
    if "high_policy_version" in metadata and high_versions != {str(metadata["high_policy_version"])}:
        raise ValueError("training metadata high_policy_version must match every rollout record")
    batch = critic_batch_provider(rollout)
    if not isinstance(batch, CentralizedCriticBatch):
        raise TypeError("critic_batch_provider must return CentralizedCriticBatch")
    batch.validate_against(rollout)
    result = coordinator.update(rollout, batch, low_evaluator=low_evaluator,
                               high_evaluator=high_evaluator)

    # The shared PPO optimizer is checkpointed by the common checkpoint API;
    # critic optimizer states are included in training_state for full resume.
    training_state = {
        "rollout_id": records[0]["data_lineage"]["rollout_id"],
        "decision_ids": [transition.decision_id for transition in rollout.transitions],
        "critic_high_optimizer": coordinator.critics.high_optimizer.state_dict(),
        "critic_low_optimizer": coordinator.critics.low_optimizer.state_dict(),
        "update_count": int(metadata.get("update_count", 0)) + 1,
    }
    save_checkpoint(checkpoint_path, coordinator.batch_runner.ppo.policy,
                    coordinator.batch_runner.ppo.optimizer, metadata, training_state)

    metrics = result.metrics()
    _finite_tree(metrics, "metrics")
    audit = {
        "audit_schema": "hierarchical-training-update-1.0.0",
        "status": "COMPLETED",
        "rollout_id": training_state["rollout_id"],
        "rollout_seed": rollout.seed,
        "policy_version": metadata["policy_version"],
        "decision_ids": training_state["decision_ids"],
        "trade_date_start": rollout.transitions[0].trade_date,
        "trade_date_end": rollout.transitions[-1].trade_date,
        "transition_count": len(rollout.transitions),
        "option_count": len({t.option_id for t in rollout.transitions}),
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "metrics": metrics,
    }
    _atomic_json(Path(audit_path), audit)
    return result


def restore_hierarchical_run(path: str | Path, *, coordinator: HierarchicalTrainingCoordinator,
                             expected: Mapping[str, Any], restore_rng: bool = True,
                             map_location: str = "cpu") -> dict[str, Any]:
    """Restore shared policy, PPO optimizer, critic optimizers, and RNG state."""
    payload = load_checkpoint(path, coordinator.batch_runner.ppo.policy,
                              coordinator.batch_runner.ppo.optimizer, expected=expected,
                              restore_rng=restore_rng, map_location=map_location)
    training_state = payload.get("training_state", {})
    required = {"critic_high_optimizer", "critic_low_optimizer", "update_count", "rollout_id"}
    missing = sorted(required - set(training_state))
    if missing:
        raise ValueError(f"checkpoint cannot fully restore hierarchical run: {', '.join(missing)}")
    coordinator.critics.high_optimizer.load_state_dict(training_state["critic_high_optimizer"])
    coordinator.critics.low_optimizer.load_state_dict(training_state["critic_low_optimizer"])
    return payload
