import json
from pathlib import Path

import pytest

from src.position_manage.daily_record_store import DailyRecordStore
from src.position_manage.production_rollout_runner import ProductionRolloutRunner


ROOT = Path(__file__).resolve().parents[1]


def _record():
    return json.loads((ROOT / "examples" / "rl_daily_record.sample.json").read_text(encoding="utf-8"))


def test_runner_ingest_and_resume(tmp_path):
    row = _record()
    runner = ProductionRolloutRunner(DailyRecordStore(tmp_path / "episode.jsonl"))
    assert runner.ingest([row]) == 1
    assert runner.ingest([row]) == 0
    rollout = runner.resume(row["data_lineage"]["rollout_id"])
    assert [t.decision_id for t in rollout.transitions] == [row["decision_id"]]


def test_runner_rejects_mixed_policy_identity(tmp_path):
    first = _record()
    second = _record()
    second["decision_id"] = "second"
    second["trade_date"] = "2026-10-27"
    second["data_lineage"]["low_policy_version"] = "other"
    runner = ProductionRolloutRunner(DailyRecordStore(tmp_path / "episode.jsonl"))
    with pytest.raises(ValueError, match="mix rollout IDs"):
        runner.ingest([first, second])
