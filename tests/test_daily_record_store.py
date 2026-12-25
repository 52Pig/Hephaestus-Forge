import json
from pathlib import Path

import pytest

from src.position_manage.daily_record_rollout import rollout_from_daily_records
from src.position_manage.daily_record_store import DailyRecordStore


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "rl_daily_record.sample.json"


def sample_record():
    return json.loads(SAMPLE.read_text(encoding="utf-8"))


def test_store_append_idempotency_and_restart(tmp_path):
    path = tmp_path / "records.jsonl"
    record = sample_record()
    store = DailyRecordStore(path)
    assert store.append(record) is True
    assert store.append(record) is False
    assert len(store) == 1

    recovered = DailyRecordStore(path)
    assert len(recovered) == 1
    assert recovered.get(record["decision_id"]) == record
    assert list(recovered.records())[0]["decision_id"] == record["decision_id"]


def test_store_rejects_changed_duplicate(tmp_path):
    path = tmp_path / "records.jsonl"
    record = sample_record()
    store = DailyRecordStore(path)
    store.append(record)
    changed = sample_record()
    changed["high_state_hash"] = "sha256:" + "b" * 64
    with pytest.raises(ValueError, match="different content"):
        store.append(changed)


def test_store_rejects_invalid_record(tmp_path):
    record = sample_record()
    record["nav_after"] = 0
    with pytest.raises(ValueError):
        DailyRecordStore(tmp_path / "records.jsonl").append(record)


def test_daily_records_rebuild_rollout(tmp_path):
    record = sample_record()
    store = DailyRecordStore(tmp_path / "records.jsonl")
    store.append(record)
    rollout = rollout_from_daily_records(store.records())
    assert rollout.seed == record["data_lineage"]["rollout_seed"]
    assert len(rollout.transitions) == 1
    transition = rollout.transitions[0]
    assert transition.decision_id == record["decision_id"]
    assert transition.reward == record["reward_total"]
    assert transition.low_log_prob == record["low_action_prob"]["old_log_prob"]
