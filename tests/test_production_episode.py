import copy
import json
import re
from pathlib import Path

import pytest
import torch

from src.inference.hierarchical_bundle import (
    BundleError,
    export_hierarchical_bundle,
    load_hierarchical_bundle,
    verify_hierarchical_bundle,
)
from src.position_manage.models.hierarchical_rl.hierarchical_policy import HierarchicalPolicy
from src.training.daily_record_store import DailyRecordStore
from src.training.production_episode import PolicyTrace, ProductionEpisode, build_daily_record


ROOT = Path(__file__).resolve().parents[1]


def _sample():
    return json.loads((ROOT / "examples" / "rl_daily_record.sample.json").read_text(encoding="utf-8"))


def _build_record(sample=None):
    row = sample or _sample()
    trace = PolicyTrace(
        high_action=row["high_action"], high_action_prob=row["high_action_prob"],
        eligible_pool=tuple(row["eligible_pool"]), exit_target=row["exit_target"],
        low_action_pre_projection=row["low_action_pre_projection"],
        low_action_prob=row["low_action_prob"],
        low_action_post_projection=row["low_action_post_projection"],
        high_state={"market": [1.0]}, low_state={"cash": 1.0},
    )
    account_before = {
        "positions": row["actual_positions_before"], "cash_cny": row["actual_cash_before"],
        "available_cash_cny": row["available_cash_before"], "frozen_cash_cny": row["frozen_cash_before"],
        "other_assets_cny": row["other_assets_before"], "other_liabilities_cny": row["other_liabilities_before"],
    }
    account_after = {
        "positions": row["actual_positions_after"], "cash_cny": row["actual_cash_after"],
        "available_cash_cny": row["available_cash_after"], "frozen_cash_cny": row["frozen_cash_after"],
        "other_assets_cny": row["other_assets_after"], "other_liabilities_cny": row["other_liabilities_after"],
    }
    execution = {key: row[key] for key in (
        "execution_risk_metrics", "target_positions", "orders", "fills", "unfilled",
        "t1_blocked", "limit_blocked", "nav_after", "reward_nav_return",
        "reward_log_return", "reward_cost_adjusted",
    )}
    return build_daily_record(
        decision_id=row["decision_id"], trade_date=row["trade_date"],
        decision_time_high=row["decision_time_high"], decision_time_low=row["decision_time_low"],
        high_feature_cutoff_time=row["high_feature_cutoff_time"],
        low_feature_cutoff_time=row["low_feature_cutoff_time"], trace=trace,
        projection_constraints=row["projection_constraints"], execution=execution,
        account_before=account_before, account_after=account_after,
        nav_before=row["nav_before"], nav_before_time=row["nav_before_time"],
        nav_reference_before=row["nav_reference_before"], nav_reference_time=row["nav_reference_time"],
        mark_time=row["mark_time"], data_lineage=row["data_lineage"],
        option_rollout=row["option_rollout"], training_trace=row["training_trace"],
    )


def test_builder_output_is_accepted_and_episode_is_idempotent(tmp_path):
    record = _build_record()
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", record["low_state_hash"])
    store = DailyRecordStore(tmp_path / "records.jsonl")
    episode = ProductionEpisode(
        store, rollout_id=record["data_lineage"]["rollout_id"],
        rollout_seed=record["data_lineage"]["rollout_seed"],
        high_policy_version=record["data_lineage"]["high_policy_version"],
        low_policy_version=record["data_lineage"]["low_policy_version"],
    )
    assert episode.append(record) is True
    assert episode.append(record) is False
    assert store.get(record["decision_id"]) == record


def test_builder_rejects_missing_execution_probability_basis_and_identity(tmp_path):
    sample = _sample()
    invalid = copy.deepcopy(sample)
    invalid["low_action_prob"]["action_basis"] = "pre_projection"
    with pytest.raises(ValueError, match="post-projection"):
        _build_record(invalid)

    record = _build_record()
    store = DailyRecordStore(tmp_path / "records.jsonl")
    episode = ProductionEpisode(store, rollout_id="wrong", rollout_seed=47,
                                high_policy_version="hier-high-0007", low_policy_version="hier-rl-0007")
    with pytest.raises(ValueError, match="identity"):
        episode.append(record)

    invalid = copy.deepcopy(sample)
    invalid["orders"] = []
    built = _build_record(invalid)
    assert built["orders"] == []


def test_hierarchical_bundle_round_trip_and_integrity(tmp_path):
    torch.manual_seed(7)
    policy = HierarchicalPolicy(4, 3, 2, hidden_dim=8)
    bundle_path = tmp_path / "bundle"
    export_hierarchical_bundle(
        bundle_path, policy, {"features": ["x"]}, {"mean": [0.0]},
        {"max_exposure": 0.8}, {"price_basis": "raw"},
        {"high_policy_version": "high-v1", "low_policy_version": "low-v1"},
    )
    verified = verify_hierarchical_bundle(bundle_path)
    assert verified["policy_versions"] == {"high": "high-v1", "low": "low-v1"}

    restored = HierarchicalPolicy(4, 3, 2, hidden_dim=8)
    load_hierarchical_bundle(bundle_path, restored)
    for key, value in policy.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key])

    with (bundle_path / "low_actor.pt").open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(BundleError, match="checksum mismatch"):
        verify_hierarchical_bundle(bundle_path)


def test_hierarchical_bundle_requires_both_policy_versions(tmp_path):
    policy = HierarchicalPolicy(4, 3, 2, hidden_dim=8)
    path = tmp_path / "bundle"
    export_hierarchical_bundle(path, policy, {}, {}, {}, {}, {"high_policy_version": "high-v1"})
    with pytest.raises(BundleError, match="both high and low"):
        verify_hierarchical_bundle(path)
