import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from tradable_labels import LabelConfig, build_tradable_labels, cross_sectional_rank


def base_data(size=8):
    return dict(
        dates=[f"2020-01-{day:02d}" for day in range(1, size + 1)],
        close=np.arange(10, 10 + size, dtype=float),
        open_price=np.arange(10, 10 + size, dtype=float),
        limit_up=np.zeros(size, dtype=bool),
        limit_down=np.zeros(size, dtype=bool),
        suspended=np.zeros(size, dtype=bool),
    )


def test_horizon_and_t_plus_one_alignment():
    data = base_data()
    labels = build_tradable_labels(**data, config=LabelConfig(horizons=(2,), cost_bps=0))
    assert labels["future_return_h2"][0] == pytest.approx(12 / 11 - 1)
    assert np.isnan(labels["future_return_h2"][-2])


def test_exit_uses_horizon_open_price_when_provided():
    data = base_data()
    exit_open = data["open_price"].copy()
    exit_open[2] = 20.0
    labels = build_tradable_labels(**data, exit_open_price=exit_open,
                                   config=LabelConfig(horizons=(2,), cost_bps=0))
    assert labels["future_return_h2"][0] == pytest.approx(20 / 11 - 1)


def test_limit_up_blocks_next_day_buy_and_limit_down_blocks_exit():
    data = base_data()
    data["limit_up"][1] = True
    data["limit_down"][2] = True
    labels = build_tradable_labels(**data, config=LabelConfig(horizons=(1,), cost_bps=0))
    assert not labels["label_valid_h1"][0]
    assert not labels["label_valid_h1"][1]


def test_suspend_and_missing_prices_are_masked():
    data = base_data()
    data["suspended"][1] = True
    data["close"][3] = np.nan
    labels = build_tradable_labels(**data, config=LabelConfig(horizons=(1,), cost_bps=0))
    assert not labels["label_valid_h1"][0]
    assert not labels["label_valid_h1"][3]


def test_cost_and_rank():
    data = base_data(5)
    labels = build_tradable_labels(**data, config=LabelConfig(horizons=(1,), cost_bps=10))
    assert labels["excess_return_h1"][0] == pytest.approx(labels["future_return_h1"][0] - 0.002)
    ranks = cross_sectional_rank([1, 3, 2], [True, True, False])
    assert ranks[0] == 0.0 and ranks[1] == 1.0 and np.isnan(ranks[2])


def test_unsorted_dates_are_rejected():
    data = base_data(3)
    data["dates"] = ["20200102", "20200101", "20200103"]
    with pytest.raises(ValueError):
        build_tradable_labels(**data, config=LabelConfig(horizons=(1,)))
