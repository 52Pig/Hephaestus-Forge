import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_momentum_feed import iter_scores


def test_feed_uses_only_lookback_dates(tmp_path):
    (tmp_path / "close").mkdir()
    (tmp_path / "open_volume").mkdir()
    dates = ["20200101", "20200102", "20200103"]
    (tmp_path / "dates.json").write_text(json.dumps(dates), encoding="utf-8")
    for index, date in enumerate(dates):
        (tmp_path / f"{date}_codes.json").write_text(json.dumps(["000001"]), encoding="utf-8")
        np.save(tmp_path / "close" / f"{date}.npy", np.array([10.0 + index]))
        np.save(tmp_path / "open_volume" / f"{date}.npy", np.array([100.0]))
    rows = list(iter_scores(tmp_path, lookback=1))
    assert rows[0]["date"] == "20200102"
    assert rows[0]["scores"][0] == (11.0 / 10.0 - 1.0)
