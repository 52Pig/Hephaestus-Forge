import copy
import json
from pathlib import Path

import pytest

from src.position_manage.daily_record_rollout import rollout_from_daily_records
from src.position_manage.hierarchical_run import run_hierarchical_update


ROOT = Path(__file__).resolve().parents[1]


def _record():
    return json.loads((ROOT / "examples" / "rl_daily_record.sample.json").read_text(encoding="utf-8"))


def test_training_update_requires_explicit_critic_inputs_before_mutation(tmp_path):
    record = _record()

    class NeverCoordinator:
        def update(self, *args, **kwargs):
            raise AssertionError("must reject missing critic data before update")

    metadata = {
        "policy_version": record["data_lineage"]["low_policy_version"],
        "data_manifest_hash": "data-sha256", "feature_manifest_hash": "feature-sha256",
        "risk_budget_version": record["data_lineage"]["risk_budget_version"],
        "seed": record["data_lineage"]["rollout_seed"], "train_period": "2018-2022",
        "validation_period": "2023",
    }
    rollout = rollout_from_daily_records([record], seed=metadata["seed"])
    assert rollout.transitions[0].metadata["daily_record"]["decision_id"] == record["decision_id"]
    with pytest.raises(ValueError, match="missing critic_inputs"):
        run_hierarchical_update(
            [record], coordinator=NeverCoordinator(), low_evaluator=lambda *_: None,
            high_evaluator=lambda *_: None, metadata=metadata,
            audit_path=tmp_path / "audit.json", checkpoint_path=tmp_path / "checkpoint.pt",
        )
    assert not (tmp_path / "audit.json").exists()
    assert not (tmp_path / "checkpoint.pt").exists()


def test_training_update_rejects_wrong_policy_identity_before_batching(tmp_path):
    record = _record()
    changed = copy.deepcopy(record)
    changed["data_lineage"]["low_policy_version"] = "other-version"
    metadata = {
        "policy_version": record["data_lineage"]["low_policy_version"],
        "data_manifest_hash": "data-sha256", "feature_manifest_hash": "feature-sha256",
        "risk_budget_version": record["data_lineage"]["risk_budget_version"],
        "seed": record["data_lineage"]["rollout_seed"], "train_period": "2018-2022",
        "validation_period": "2023",
    }
    with pytest.raises(ValueError, match="metadata policy_version"):
        run_hierarchical_update(
            [changed], coordinator=object(), low_evaluator=lambda *_: None,
            high_evaluator=lambda *_: None, metadata=metadata,
            audit_path=tmp_path / "audit.json", checkpoint_path=tmp_path / "checkpoint.pt",
        )


def test_training_update_rejects_mixed_policy_versions_before_batching(tmp_path):
    first = _record()
    second = copy.deepcopy(first)
    second["decision_id"] = "2026-10-27T01"
    second["trade_date"] = "2026-10-27"
    second["data_lineage"]["low_policy_version"] = "other-version"
    metadata = {
        "policy_version": first["data_lineage"]["low_policy_version"],
        "data_manifest_hash": "data-sha256", "feature_manifest_hash": "feature-sha256",
        "risk_budget_version": first["data_lineage"]["risk_budget_version"],
        "seed": first["data_lineage"]["rollout_seed"], "train_period": "2018-2022",
        "validation_period": "2023",
    }
    with pytest.raises(ValueError, match="mixed low-level policy"):
        run_hierarchical_update(
            [first, second], coordinator=object(), low_evaluator=lambda *_: None,
            high_evaluator=lambda *_: None, metadata=metadata,
            audit_path=tmp_path / "audit.json", checkpoint_path=tmp_path / "checkpoint.pt",
        )
