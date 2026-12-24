import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from filter_kpl_scores_rolling_gate import apply_gate, prior_rolling_quantile


def test_prior_quantile_excludes_current_value():
    values = pd.Series([1.0, 2.0, 3.0])
    threshold = prior_rolling_quantile(values, window=2, quantile=1.0,
                                       min_history=1)
    assert np.isnan(threshold.iloc[0])
    assert threshold.iloc[1] == 1.0
    assert threshold.iloc[2] == 2.0


def test_gate_selects_only_top1_rows_after_history_is_available():
    frame = pd.DataFrame({
        "date": ["20250101", "20250102", "20250103"],
        "theme_code": ["a", "b", "c"],
        "model_probability": [0.2, 0.8, 0.7],
    })
    selected, diagnostics = apply_gate(frame, window=2, quantile=0.5,
                                       min_history=1)
    assert selected.date.tolist() == ["20250102", "20250103"]
    assert diagnostics.rolling_gate_selected.tolist() == [False, True, True]

