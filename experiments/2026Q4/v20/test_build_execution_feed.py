import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_execution_feed import build


def test_non_signal_bar_does_not_use_trade_day_close_as_reference(tmp_path):
    for field in ("open", "close", "high", "low", "amount", "open_volume", "limit_up", "limit_down"):
        (tmp_path / field).mkdir()
    dates = ["20200101", "20200102"]
    (tmp_path / "dates.json").write_text(json.dumps(dates), encoding="utf-8")
    (tmp_path / "20200101_codes.json").write_text(json.dumps(["A"]), encoding="utf-8")
    (tmp_path / "20200102_codes.json").write_text(json.dumps(["A", "B"]), encoding="utf-8")
    for field, values in {"open": [10.0, 10.0], "close": [11.0, 9.0],
                          "high": [11.0, 10.0], "low": [9.0, 8.0],
                          "amount": [1000.0, 1000.0], "open_volume": [1000, 1000],
                          "limit_up": [0.0, 10.0], "limit_down": [0.0, 0.0]}.items():
        np.save(tmp_path / field / "20200102.npy", np.asarray(values))
    np.save(tmp_path / "close" / "20200101.npy", np.asarray([10.0]))
    signals = tmp_path / "signals.jsonl"
    signals.write_text(json.dumps({"date": "20200101", "codes": ["A"], "scores": [1.0]}) + "\n", encoding="utf-8")
    output = tmp_path / "feed.jsonl"
    assert build(signals, tmp_path, output) == 1
    row = json.loads(output.read_text(encoding="utf-8"))
    assert row["bars"]["B"]["reference_price"] is None
    assert row["bars"]["B"]["sell_queue_empty"] is True
    assert set(row["market_regime"]) >= {"return_20", "breadth_20"} or row["market_regime"] == {}


def test_execution_feed_preserves_market_regime(tmp_path):
    for field in ("open", "close", "high", "low", "amount", "open_volume", "limit_up", "limit_down"):
        (tmp_path / field).mkdir()
    dates = ["20200101", "20200102"]
    (tmp_path / "dates.json").write_text(json.dumps(dates), encoding="utf-8")
    for date in dates:
        (tmp_path / f"{date}_codes.json").write_text(json.dumps(["A"]), encoding="utf-8")
        for field, value in {"open": 10.0, "close": 10.0, "high": 10.0,
                             "low": 10.0, "amount": 1000.0, "open_volume": 1000,
                             "limit_up": 0.0, "limit_down": 0.0}.items():
            np.save(tmp_path / field / f"{date}.npy", np.array([value]))
    signal = tmp_path / "signals.jsonl"
    signal.write_text(json.dumps({"date": dates[0], "codes": ["A"], "scores": [1.0],
                                  "market_regime": {"return_20": -0.1}}) + "\n",
                      encoding="utf-8")
    output = tmp_path / "execution.jsonl"
    build(signal, tmp_path, output)
    row = json.loads(output.read_text(encoding="utf-8"))
    assert row["market_regime"] == {"return_20": -0.1}


def test_close_after_open_does_not_change_opening_executability(tmp_path):
    for field in ("open", "close", "high", "low", "amount", "open_volume", "limit_up", "limit_down"):
        (tmp_path / field).mkdir()
    dates = ["20200101", "20200102"]
    (tmp_path / "dates.json").write_text(json.dumps(dates), encoding="utf-8")
    for date in dates:
        (tmp_path / f"{date}_codes.json").write_text(json.dumps(["A"]), encoding="utf-8")
    values = {
        "open": {"20200101": [10.0], "20200102": [10.0]},
        "close": {"20200101": [10.0], "20200102": [0.0]},
        "high": {"20200101": [10.0], "20200102": [10.0]},
        "low": {"20200101": [10.0], "20200102": [9.0]},
        "amount": {"20200101": [1000.0], "20200102": [1000.0]},
        "open_volume": {"20200101": [1000], "20200102": [1000]},
        "limit_up": {"20200101": [0.0], "20200102": [0.0]},
        "limit_down": {"20200101": [0.0], "20200102": [0.0]},
    }
    for field, by_date in values.items():
        for date, row in by_date.items():
            np.save(tmp_path / field / f"{date}.npy", np.asarray(row))
    signals = tmp_path / "signals.jsonl"
    signals.write_text(json.dumps({"date": "20200101", "codes": ["A"],
                                   "scores": [1.0]}) + "\n", encoding="utf-8")
    output = tmp_path / "feed.jsonl"
    build(signals, tmp_path, output)
    row = json.loads(output.read_text(encoding="utf-8"))
    assert row["bars"]["A"]["suspended"] is False
    assert row["bars"]["A"]["volume"] == 1000
