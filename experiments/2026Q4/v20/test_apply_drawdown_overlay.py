from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_drawdown_overlay import apply_overlay


def test_overlay_triggers_on_realized_drawdown_and_recovers_causally():
    returns = np.asarray([0.0, -0.06, 0.0, 0.04, 0.04, 0.01])
    frame = pd.DataFrame({
        "date": [str(i) for i in range(len(returns))],
        "daily_return": returns,
        "equity": np.cumprod(1 + returns),
        "invested": [False, True, False, True, True, True],
    })
    result, metrics = apply_overlay(frame, trigger=0.05, recovery=0.03,
                                    reduced_exposure=0.0)
    assert result.overlay_exposure.tolist() == [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    assert metrics["throttle_days"] == 2
    assert metrics["max_drawdown"] > -0.07


@pytest.mark.parametrize("trigger,recovery,exposure", [
    (0.0, 0.0, 0.5), (0.1, 0.1, 0.5), (0.1, 0.2, 0.5), (0.1, 0.0, 1.1),
])
def test_overlay_rejects_invalid_controls(trigger, recovery, exposure):
    frame = pd.DataFrame({"date": ["1"], "daily_return": [0.0],
                          "equity": [1.0], "invested": [False]})
    with pytest.raises(ValueError):
        apply_overlay(frame, trigger, recovery, exposure)
