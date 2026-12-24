import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from run_rebalance_suite import execution_paths, run_suite, stream_days


def test_execution_paths_are_chronological(tmp_path):
    for year in range(2021, 2024):
        (tmp_path / f"execution_{year}.jsonl").write_text("", encoding="utf-8")
    assert execution_paths(tmp_path, 2021, 2023) == [
        tmp_path / "execution_2021.jsonl",
        tmp_path / "execution_2022.jsonl",
        tmp_path / "execution_2023.jsonl",
    ]


def test_run_suite_rejects_unknown_scenario(tmp_path):
    for year in range(2021, 2023):
        (tmp_path / f"execution_{year}.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown scenarios"):
        run_suite(tmp_path, tmp_path / "out", 2021, 2022, 10, 0.5, 20, 0,
                  ["unknown"])


def test_stream_days_applies_inclusive_date_window(tmp_path):
    row = {
        "date": "20210102", "codes": [], "scores": [], "bars": {},
        "market_regime": {},
    }
    (tmp_path / "execution_2021.jsonl").write_text(
        json.dumps({**row, "date": "20210101"}) + "\n"
        + json.dumps(row) + "\n"
        + json.dumps({**row, "date": "20210103"}) + "\n",
        encoding="utf-8",
    )
    rows = list(stream_days([tmp_path / "execution_2021.jsonl"],
                            start_date="20210102", end_date="20210102"))
    assert [item["date"] for item in rows] == ["20210102"]


def test_stream_days_does_not_trust_close_derived_suspended_flag(tmp_path):
    row = {
        "date": "20210102", "codes": ["A"], "scores": [1.0],
        "bars": {"A": {"open": 10.0, "close": 0.0, "high": 10.0,
                         "low": 9.0, "volume": 10000, "amount": 100000,
                         "suspended": True}},
        "market_regime": {},
    }
    path = tmp_path / "execution_2021.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    loaded = next(stream_days([path]))
    assert loaded["bars"]["A"].suspended is False
