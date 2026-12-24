import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kpl_theme_real_heat_survival import (
    build_episode_entries,
    build_episode_risk_set,
    build_episode_targets,
    build_hot_state,
    survival_from_hazard,
)


def test_hot_state_uses_top_k_and_observed_mask():
    observed = np.asarray([[True, True, False, True]])
    heat_pct = np.asarray([[1.0, 0.5, np.nan, 0.75]], dtype=np.float32)
    hot = build_hot_state(observed, heat_pct, top_k=2)
    assert hot.tolist() == [[True, False, False, True]]


def test_episode_entries_restart_only_after_previous_hot_state():
    hot = np.asarray([
        [True], [True], [False], [False], [True], [False], [True],
    ])
    entries = build_episode_entries(hot)
    assert entries[:, 0].tolist() == [True, False, False, False, True, False, False]


def test_two_cold_sessions_end_episode_and_one_cold_is_tolerated():
    hot = np.asarray([
        [True], [False], [True], [False], [False], [True],
    ])
    entries = build_episode_entries(hot)
    features = np.ones((len(hot), 1, 1), dtype=np.float32)
    x, y, signals = build_episode_risk_set(features, hot, entries, 5, 2)
    assert signals.tolist() == [0, 0, 0, 0]
    assert y.tolist() == [0, 0, 0, 1]
    assert entries[:, 0].tolist() == [True, False, False, False, False, True]


def test_episode_targets_are_valid_only_for_completed_future_horizon():
    hot = np.asarray([
        [True], [False], [True], [False], [False], [True],
    ])
    entries = build_episode_entries(hot)
    targets, valid = build_episode_targets(hot, entries, [3], 2)
    assert targets[3][0, 0] == 1.0
    assert valid[3][0, 0]
    assert np.isnan(targets[3][-1, 0])
    assert not valid[3][-1, 0]


def test_survival_curve_is_monotone_and_validates_hazards():
    result = survival_from_hazard(np.asarray([[0.2, 0.5, 0.0]]))
    assert np.all(np.diff(result[0]) <= 0)
    assert np.allclose(result, [[0.8, 0.4, 0.4]])
    with pytest.raises(ValueError):
        survival_from_hazard(np.asarray([[0.2, 1.1]]))
