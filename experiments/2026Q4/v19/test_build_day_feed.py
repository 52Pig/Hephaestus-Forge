import json
from pathlib import Path

import numpy as np

from build_day_feed import build_day


def test_build_day_joins_by_code(tmp_path: Path):
    right = tmp_path / "right"
    execution = tmp_path / "execution"
    right.mkdir()
    for field in ("open", "close", "high", "low", "volume", "amount"):
        (execution / field).mkdir(parents=True)
    date = "20250102"
    (right / f"{date}_codes.json").write_text(json.dumps(["B", "A"]), encoding="utf-8")
    np.save(right / f"{date}_log_return.npy", np.array([0.2, 0.1]))
    (execution / f"{date}_codes.json").write_text(json.dumps(["A", "B"]), encoding="utf-8")
    for field in ("open", "close", "high", "low", "volume", "amount"):
        np.save(execution / field / f"{date}.npy", np.array([10.0, 20.0]))
    day = build_day(right, execution, date)
    assert day["codes"] == ["B", "A"]
    assert day["bars"]["B"].open == 20.0
