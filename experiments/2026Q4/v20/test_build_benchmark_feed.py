import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from build_benchmark_feed import build


def _cache(root: Path):
    (root / "close").mkdir()
    (root / "amount").mkdir()
    dates = ["20200101", "20200102", "20200103", "20200104"]
    (root / "dates.json").write_text(json.dumps(dates), encoding="utf-8")
    for i, date in enumerate(dates):
        (root / f"{date}_codes.json").write_text(json.dumps(["A", "B"]), encoding="utf-8")
        np.save(root / "close" / f"{date}.npy", np.asarray([10.0 + i, 20.0 - i]))
        np.save(root / "amount" / f"{date}.npy", np.asarray([1000.0, 100.0]))


def test_cash_is_empty_and_sorted(tmp_path):
    _cache(tmp_path)
    out = tmp_path / "cash.jsonl"
    assert build(tmp_path, out, "cash", lookback=1) == 3
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [row["date"] for row in rows] == ["20200101", "20200102", "20200103"]
    assert all(row["codes"] == [] and row["scores"] == [] for row in rows)


def test_momentum_uses_only_lookback_prices(tmp_path):
    _cache(tmp_path)
    out = tmp_path / "momentum.jsonl"
    build(tmp_path, out, "momentum", lookback=1, max_days=1)
    row = json.loads(out.read_text(encoding="utf-8"))
    assert row["date"] == "20200102"
    assert row["codes"] == ["A", "B"]
    assert row["scores"][0] == pytest.approx(1 / 10)
    assert row["scores"][1] == pytest.approx(-1 / 20)


def test_invalid_benchmark_rejected(tmp_path):
    _cache(tmp_path)
    with pytest.raises(ValueError):
        build(tmp_path, tmp_path / "x", "future_return")


def test_low_volatility_uses_historical_return_dispersion(tmp_path):
    _cache(tmp_path)
    out = tmp_path / "low_volatility.jsonl"
    build(tmp_path, out, "low_volatility", lookback=2, max_days=1)
    row = json.loads(out.read_text(encoding="utf-8"))
    assert row["date"] == "20200103"
    assert len(row["codes"]) == 2
    assert len(row["scores"]) == 2


def test_liquid_low_volatility_filters_on_signal_day_amount(tmp_path):
    _cache(tmp_path)
    out = tmp_path / "liquid.jsonl"
    build(tmp_path, out, "low_volatility_liquid", lookback=2, max_days=1)
    row = json.loads(out.read_text(encoding="utf-8"))
    assert row["date"] == "20200103"
    assert row["codes"] == ["A"]
