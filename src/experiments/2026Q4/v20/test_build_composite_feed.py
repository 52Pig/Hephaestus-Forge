import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_composite_feed import build


def test_composite_feed_is_streamable(tmp_path):
    (tmp_path / "close").mkdir()
    (tmp_path / "open_volume").mkdir()
    dates = ["20200101", "20200102", "20200103"]
    (tmp_path / "dates.json").write_text(json.dumps(dates), encoding="utf-8")
    for index, date in enumerate(dates):
        (tmp_path / f"{date}_codes.json").write_text(json.dumps(["A", "B"]), encoding="utf-8")
        np.save(tmp_path / "close" / f"{date}.npy", np.array([10 + index, 20 + index], dtype=float))
        np.save(tmp_path / "open_volume" / f"{date}.npy", np.array([100, 200], dtype=float))
    output = tmp_path / "scores.jsonl"
    assert build(tmp_path, output, lookback=2) == 1
    assert len(output.read_text(encoding="utf-8").splitlines()) == 1
