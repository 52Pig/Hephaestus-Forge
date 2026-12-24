import json
from pathlib import Path

import numpy as np

from execution_cache_validator import validate_day


def test_validate_day_accepts_aligned_cache(tmp_path: Path):
    (tmp_path / "close").mkdir()
    (tmp_path / "open").mkdir()
    (tmp_path / "high").mkdir()
    (tmp_path / "low").mkdir()
    (tmp_path / "volume").mkdir()
    (tmp_path / "amount").mkdir()
    date = "20250102"
    (tmp_path / f"{date}_codes.json").write_text(json.dumps(["000001.SZ"]), encoding="utf-8")
    for field in ("open", "close", "high", "low", "volume", "amount"):
        np.save(tmp_path / field / f"{date}.npy", np.array([1.0]))
    assert validate_day(tmp_path, date) == []


def test_validate_day_rejects_length_mismatch(tmp_path: Path):
    (tmp_path / "close").mkdir()
    date = "20250102"
    (tmp_path / f"{date}_codes.json").write_text(json.dumps(["000001.SZ"]), encoding="utf-8")
    np.save(tmp_path / "close" / f"{date}.npy", np.array([1.0, 2.0]))
    errors = validate_day(tmp_path, date)
    assert any("close length" in error for error in errors)
