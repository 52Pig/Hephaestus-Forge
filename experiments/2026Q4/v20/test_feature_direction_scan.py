import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from feature_direction_scan import scan


def _cache(root: Path) -> Path:
    dates = [f"202001{i:02d}" for i in range(1, 8)]
    (root / "dates.json").write_text(json.dumps(dates), encoding="utf-8")
    for index, date in enumerate(dates):
        codes = [f"S{i:02d}" for i in range(12)]
        (root / f"{date}_codes.json").write_text(json.dumps(codes), encoding="utf-8")
        for field in ("close",):
            (root / field).mkdir(exist_ok=True)
            values = np.asarray([100 + i * (index + 1) for i in range(12)], dtype=float)
            np.save(root / field / f"{date}.npy", values)
    return root


def test_scan_restricts_signal_dates_to_requested_split(tmp_path: Path):
    cache = _cache(tmp_path)
    result = scan(cache, lookbacks=(2,), horizon=1,
                  start_date="20200104", end_date="20200105")
    assert result["2"]["days"] == 2


def test_scan_rejects_reversed_date_range(tmp_path: Path):
    cache = _cache(tmp_path)
    with pytest.raises(ValueError, match="start_date"):
        scan(cache, lookbacks=(2,), start_date="20200106", end_date="20200104")
