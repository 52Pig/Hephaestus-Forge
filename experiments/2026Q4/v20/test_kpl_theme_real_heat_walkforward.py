import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kpl_theme_real_heat_walkforward import (
    _cross_sectional_percentile,
    build_features,
    build_targets,
    load_snapshot_panel,
    odd_horizons,
    walk_forward_prediction_groups,
)


def test_only_odd_positive_horizons_are_accepted():
    assert odd_horizons([9, 3, 5, 3]) == [3, 5, 9]
    with pytest.raises(ValueError, match="odd"):
        odd_horizons([3, 4, 5])


def test_heat_percentile_places_larger_strength_higher():
    result = _cross_sectional_percentile(
        np.asarray([[10.0, 20.0, 30.0]], dtype=np.float32))
    assert result[0, 2] > result[0, 1] > result[0, 0]
    assert np.allclose(result, [[1 / 3, 2 / 3, 1.0]])


def test_target_means_future_top_k_and_absent_theme_is_cold():
    observed = np.asarray([
        [True, True, True],
        [True, False, True],
        [True, True, True],
    ])
    heat_pct = np.asarray([
        [1.0, 2 / 3, 1 / 3],
        [1.0, np.nan, 1 / 2],
        [1.0, 2 / 3, 1 / 3],
    ], dtype=np.float32)
    _, targets, valid = build_targets(observed, heat_pct, [1], top_k=1)
    assert targets[1][0].tolist() == [1.0, 0.0, 0.0]
    assert valid[1][0].tolist() == [True, True, True]
    assert np.isnan(targets[1][-1]).all()


def test_endpoint_target_is_not_a_continuous_sustainability_label():
    observed = np.ones((4, 2), dtype=bool)
    heat_pct = np.asarray([
        [1.0, 0.5],
        [0.5, 1.0],  # theme 0 temporarily leaves Top-1
        [1.0, 0.5],
        [1.0, 0.5],  # theme 0 is Top-1 again at the horizon endpoint
    ], dtype=np.float32)
    _, targets, valid = build_targets(observed, heat_pct, [3], top_k=1)
    # The current target is endpoint membership only; the intermediate exit
    # does not change the positive label. This pins down its exact semantics.
    assert targets[3][0].tolist() == [1.0, 0.0]
    assert valid[3][0].tolist() == [True, True]


def test_window_fraction_target_counts_future_sessions_and_excludes_signal_day():
    observed = np.ones((5, 2), dtype=bool)
    heat_pct = np.asarray([
        [0.5, 1.0],  # signal-day rank must not enter the outcome
        [1.0, 0.5],
        [0.5, 1.0],
        [1.0, 0.5],
        [0.5, 1.0],
    ], dtype=np.float32)
    _, targets, valid = build_targets(
        observed, heat_pct, [3], top_k=1,
        target_mode="window_fraction", persistence_threshold=2 / 3)
    assert targets[3][0].tolist() == [1.0, 0.0]
    assert valid[3][0].tolist() == [True, True]


def test_window_fraction_target_invalidates_incomplete_future_snapshot():
    observed = np.ones((5, 2), dtype=bool)
    observed[2] = False
    heat_pct = np.asarray([
        [1.0, 0.5], [1.0, 0.5], [np.nan, np.nan],
        [1.0, 0.5], [1.0, 0.5],
    ], dtype=np.float32)
    _, targets, valid = build_targets(
        observed, heat_pct, [3], top_k=1,
        target_mode="window_fraction")
    assert not valid[3][0].any()
    assert np.isnan(targets[3][0]).all()


def test_window_fraction_target_validates_mode_and_threshold():
    observed = np.ones((4, 2), dtype=bool)
    heat = np.asarray([[1.0, 0.5]] * 4, dtype=np.float32)
    with pytest.raises(ValueError, match="target_mode"):
        build_targets(observed, heat, [1], top_k=1, target_mode="continuous")
    with pytest.raises(ValueError, match="persistence_threshold"):
        build_targets(observed, heat, [1], top_k=1,
                      target_mode="window_fraction", persistence_threshold=0)


def test_monthly_walk_forward_groups_do_not_cross_calendar_months():
    dates = np.asarray(["20260130", "20260202", "20260203", "20260302"])
    groups = walk_forward_prediction_groups(dates, np.arange(4), "monthly")
    assert [group.tolist() for group in groups] == [[0], [1, 2], [3]]


def test_daily_walk_forward_creates_one_fit_group_per_session():
    dates = np.asarray(["20260130", "20260202"])
    groups = walk_forward_prediction_groups(dates, np.arange(2), "daily")
    assert [group.tolist() for group in groups] == [[0], [1]]


def test_feature_values_at_signal_date_do_not_depend_on_future_rows():
    observed = np.ones((15, 2), dtype=bool)
    heat = np.tile(np.asarray([0.8, 0.2], dtype=np.float32), (15, 1))
    change = np.zeros((15, 2), dtype=np.float32)
    flow = np.tile(np.asarray([0.6, 0.4], dtype=np.float32), (15, 1))
    original, names = build_features(observed, heat, change, flow)
    changed_heat = heat.copy()
    changed_heat[10:] = changed_heat[10:, ::-1]
    changed, _ = build_features(observed, changed_heat, change, flow)
    assert np.allclose(original[:10], changed[:10], equal_nan=True)
    assert names.index("heat_mean5") >= 0


def test_features_keep_missing_api_fields_as_missing_values():
    observed = np.ones((12, 2), dtype=bool)
    heat = np.tile(np.asarray([0.8, 0.2], dtype=np.float32), (12, 1))
    change = np.zeros((12, 2), dtype=np.float32)
    flow = np.tile(np.asarray([0.6, 0.4], dtype=np.float32), (12, 1))
    observed[6, 0] = False
    heat[6, 0] = np.nan
    change[6, 0] = np.nan
    flow[6, 0] = np.nan
    features, _ = build_features(observed, heat, change, flow)
    assert np.isnan(features[8, 0]).any()
    assert np.isfinite(features[11, 1]).any()


def test_load_snapshot_panel_combines_separate_data_directories(tmp_path):
    import json
    import pandas as pd

    roots = [tmp_path / "train", tmp_path / "backtest"]
    dates = ["20241231", "20250102"]
    for root, day, heat in zip(roots, dates, [10.0, 20.0]):
        (root / "days").mkdir(parents=True)
        pd.DataFrame([{"date": day, "status": "ok"}]).to_csv(
            root / "manifest.csv", index=False)
        (root / "days" / f"{day}.json").write_text(json.dumps({
            "records": [["T1", "theme", heat, 1.0, 0, 4, 5]],
        }), encoding="utf-8")

    loaded = load_snapshot_panel(roots)

    assert loaded[0].tolist() == dates
    assert loaded[1].tolist() == ["T1"]
    assert loaded[2].all()
    assert loaded[3].shape == (2, 1)
