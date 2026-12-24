import json
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from gbdt_tradable_labels import date_samples


def test_date_samples_uses_t_plus_one_and_masks_limits(tmp_path):
    for field in ("close", "open", "open_volume", "limit_up", "limit_down"):
        (tmp_path / field).mkdir()
    dates = [f"2020010{i}" for i in range(1, 8)]
    (tmp_path / "dates.json").write_text(json.dumps(dates), encoding="utf-8")
    for i, date in enumerate(dates):
        (tmp_path / f"{date}_codes.json").write_text(json.dumps(["A"]), encoding="utf-8")
        np.save(tmp_path / "close" / f"{date}.npy", np.array([10.0 + i]))
        np.save(tmp_path / "open" / f"{date}.npy", np.array([10.0 + i]))
        np.save(tmp_path / "open_volume" / f"{date}.npy", np.array([1000.0]))
        np.save(tmp_path / "limit_up" / f"{date}.npy", np.array([0.0]))
        np.save(tmp_path / "limit_down" / f"{date}.npy", np.array([0.0]))
    np.save(tmp_path / "open" / "20200105.npy", np.array([13.5]))
    x, y = date_samples(tmp_path, dates, 2, 2, 2, 100)
    assert x.shape == (1, 5)
    assert y[0] == pytest.approx(13.5 / 13.0 - 1.0 - 0.0024)
