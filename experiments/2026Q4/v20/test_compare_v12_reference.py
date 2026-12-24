import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from compare_v12_reference import rolling_windows


def test_rolling_windows_uses_fixed_number_of_daily_returns():
    daily = [
        {"date": f"2021-01-{index + 1:02d}", "value": 1_000_000.0 * 1.001 ** (index + 1)}
        for index in range(380)
    ]

    rows = rolling_windows(daily, window=379)

    assert len(rows) == 2
    assert rows[0]["total_return"] == pytest.approx(1.001 ** 379 - 1.0)
    assert rows[0]["max_drawdown"] == pytest.approx(0.0)


def test_rolling_windows_rejects_too_short_series():
    with pytest.raises(ValueError, match="too short"):
        rolling_windows([{"date": "2021-01-01", "value": 1_000_000.0}], window=2)
