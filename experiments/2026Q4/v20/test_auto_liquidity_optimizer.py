import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from auto_liquidity_optimizer import candidate_grid, filtered_days


def test_liquidity_grid_is_predeclared_and_varied():
    candidates = candidate_grid()
    assert len(candidates) == 16
    assert {candidate.liquidity_quantile for candidate in candidates} >= {
        0.00, 0.25, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95,
    }


def test_filter_uses_signal_date_amount_and_preserves_rank_order(tmp_path: Path):
    (tmp_path / "amount").mkdir()
    (tmp_path / "20200102_codes.json").write_text(
        json.dumps(["A", "B", "C", "D"]), encoding="utf-8",
    )
    np.save(tmp_path / "amount" / "20200102.npy", np.asarray([10, 20, 30, 40]))
    day = {
        "date": "20200103",
        "signal_date": "20200102",
        "codes": ["D", "C", "B", "A"],
        "scores": [4.0, 3.0, 2.0, 1.0],
    }

    result = list(filtered_days(iter([day]), tmp_path, quantile=0.50))

    assert result[0]["codes"] == ["D", "C"]
    assert result[0]["scores"] == [4.0, 3.0]


def test_filter_requires_signal_date(tmp_path: Path):
    with pytest.raises(ValueError, match="signal_date"):
        list(filtered_days(iter([{"date": "20200103", "codes": [], "scores": []}]),
                           tmp_path, quantile=0.5))


def test_filter_rejects_out_of_range_quantile(tmp_path: Path):
    with pytest.raises(ValueError, match="quantile"):
        list(filtered_days(iter([]), tmp_path, quantile=1.0))
