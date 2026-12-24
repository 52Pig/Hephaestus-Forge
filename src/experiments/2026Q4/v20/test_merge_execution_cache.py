import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from merge_execution_cache import merge, normalize_code


def test_normalize_code_uses_exchange_prefixes():
    assert normalize_code("000001") == "000001.SZ"
    assert normalize_code("600000") == "600000.SH"
    assert normalize_code("688001") == "688001.SH"
    assert normalize_code("830001") == "830001.BJ"


def _write_day(root: Path, date: str, codes: list[str], value: float) -> None:
    fields = ("open", "close", "high", "low", "amount", "open_volume", "volume",
              "limit_up", "limit_down")
    (root / f"{date}_codes.json").write_text(json.dumps(codes), encoding="utf-8")
    for field in fields:
        (root / field).mkdir(parents=True, exist_ok=True)
        np.save(root / field / f"{date}.npy", np.asarray([value] * len(codes)))


def test_merge_adds_later_dates_and_open_volume(tmp_path: Path):
    base, extension, output = (tmp_path / name for name in ("base", "extension", "output"))
    base.mkdir(); extension.mkdir()
    _write_day(base, "20251231", ["000001.SZ"], 1.0)
    _write_day(extension, "20260105", ["000001"], 2.0)
    (base / "dates.json").write_text(json.dumps(["20251231"]), encoding="utf-8")
    (extension / "dates.json").write_text(json.dumps(["20260105"]), encoding="utf-8")
    result = merge(base, extension, output, "20260529")
    assert result["end"] == "20260105"
    assert json.loads((output / "20260105_codes.json").read_text()) == ["000001.SZ"]
    assert np.load(output / "open_volume" / "20260105.npy")[0] == 2.0


def test_merge_rejects_daily_volume_mislabeled_as_open_volume(tmp_path: Path):
    base, extension, output = (tmp_path / name for name in ("base", "extension", "output"))
    base.mkdir(); extension.mkdir()
    _write_day(base, "20251231", ["000001.SZ"], 1.0)
    _write_day(extension, "20260105", ["000001"], 2.0)
    (base / "dates.json").write_text(json.dumps(["20251231"]), encoding="utf-8")
    (extension / "dates.json").write_text(json.dumps(["20260105"]), encoding="utf-8")
    (extension / "open_volume" / "20260105.npy").unlink()
    (extension / "open_volume").rmdir()
    import pytest
    with pytest.raises(FileNotFoundError, match="not an execution-complete cache"):
        merge(base, extension, output, "20260529")
    assert not output.exists()
