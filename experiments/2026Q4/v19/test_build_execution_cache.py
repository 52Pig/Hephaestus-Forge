import json
from pathlib import Path

import numpy as np

from build_execution_cache import build


def test_build_execution_cache(tmp_path: Path):
    source = tmp_path / "hs_quant_base_20250102.json"
    source.write_text(json.dumps({"000001.SZ": {"d": [
        [1, 10, 10.1, 10.2, 9.9, 100, 1000],
        [2, 10.1, 10.2, 10.3, 10.0, 200, 2000],
    ]}}), encoding="utf-8")
    output = tmp_path / "cache"
    build([source], output)
    assert np.load(output / "open" / "20250102.npy")[0] == 10
    assert np.load(output / "volume" / "20250102.npy")[0] == 300
    assert json.loads((output / "20250102_codes.json").read_text()) == ["000001.SZ"]
