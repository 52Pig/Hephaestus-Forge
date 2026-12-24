import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kpl_theme_ml_walkforward import (
    aggregate_panel,
    calendar_gaps,
    combine_sustainability_component_scores,
    cross_sectional_rank_target,
    make_sustainability_labels,
    matured_train_days,
    matured_rolling_mean,
    feature_names_for_profile,
    fixed_development_quantile_sweep,
    mean_daily_auc,
    mean_daily_rank_ic,
    precision_gate_metrics,
    ranking_group_sizes,
    rolling_past_quantile,
    rolling_sum,
    stock_scores,
)
from kpl_theme_stock_portfolio_eval import (
    PositionDataError,
    apply_realized_loss_outcomes,
    consume_loss_cooldown,
    external_member_candidates,
    one_position_daily_returns,
    portfolio_weights,
    scheduled_signal_dates,
    trailing_series_quantile,
)
from kpl_theme_blend_oos_scores import blend_score_frames
from kpl_theme_stock_lambdarank import (
    binary_ranking_metrics,
    build_stock_panel,
    clean_stock_returns,
    forward_execution_log_returns,
    forward_execution_market_log_returns,
    make_stock_binary_targets,
)
from kpl_theme_duration_walkforward import (
    build_hot_state,
    build_persistence_labels,
    build_sustainable_labels,
    build_episode_persistence_labels,
    build_duration_features,
    build_duration_history_features,
    build_candidate_state,
    build_episode_entry_state,
    duration_buckets_from_labels,
    future_hot_duration,
    load_theme_embedding_features,
    monotone_survival,
    validate_duration_horizons,
    _top1_metrics,
)
from kpl_theme_discrete_hazard import (
    build_episode_risk_set,
    survival_from_hazard,
)


def _synthetic_prices(n_days=100, n_stocks=10):
    rng = np.random.default_rng(7)
    close = np.ones((n_days, n_stocks), dtype=np.float32) * 20.0
    daily = rng.normal(0.0005, 0.01, size=(n_days - 1, n_stocks)).astype(np.float32)
    close[1:] = close[0] * np.cumprod(1.0 + daily, axis=0)
    amount = np.ones_like(close) * 10_000_000
    open_ = close.copy()
    high = close * 1.01
    low = close * 0.99
    return {"open": open_, "high": high, "low": low,
            "close": close, "amount": amount}


def test_rolling_sum_is_trailing_only():
    values = np.arange(1, 8, dtype=np.float32)[:, None]
    result = rolling_sum(values, 3)[:, 0]
    assert np.isnan(result[1])
    assert result[2] == 6
    assert result[3] == 9


def test_rank_target_is_daily_cross_sectional_and_respects_valid_rows():
    values = np.asarray([[0.2, -0.1, 0.1, 99.0], [2.0, 1.0, 3.0, 4.0]])
    valid = np.asarray([[True, True, True, False], [False, False, False, False]])
    target = cross_sectional_rank_target(values, valid)
    assert np.allclose(target[0, :3], [1.0, 0.0, 0.5])
    assert np.isnan(target[0, 3])
    assert np.isnan(target[1]).all()


def test_walk_forward_training_ends_before_first_test_label_window():
    train_days = matured_train_days(first_test_day=100, horizon=10)
    assert train_days[-1] == 89
    assert train_days[-1] + 10 == 99
    assert np.all(train_days + 10 < 100)


def test_matured_training_window_can_be_limited_without_overlapping_test_labels():
    train_days = matured_train_days(1000, 10, lookback_sessions=252)
    assert train_days[0] == 748
    assert train_days[-1] == 989
    assert np.all(train_days + 10 < 1000)


def test_development_validation_and_backtest_years_are_disjoint():
    years = np.asarray([2023, 2024, 2025, 2026])
    development = years <= 2023
    validation = (years >= 2024) & (years <= 2025)
    backtest = years == 2026
    assert development.tolist() == [True, False, False, False]
    assert validation.tolist() == [False, True, True, False]
    assert backtest.tolist() == [False, False, False, True]


def test_stock_binary_targets_exclude_unmatured_rows():
    future = np.asarray([[0.01, -0.02, 0.0], [0.04, 0.02, -0.01]])
    valid = np.asarray([[True, True, False], [True, False, True]])
    target = make_stock_binary_targets(future, valid)
    assert target[0].tolist()[:2] == [1.0, 0.0]
    assert np.isnan(target[0, 2])
    assert np.isnan(target[1, 1])
    assert target[1, 2] == 0.0


def test_stock_binary_metrics_ignore_unmatured_rows():
    metrics = binary_ranking_metrics(
        np.asarray([1.0, 0.0, np.nan]), np.asarray([0.8, 0.2, 1.0]))
    assert metrics["rows"] == 2
    assert metrics["auc"] == 1.0
    assert metrics["average_precision"] == 1.0


def test_execution_aligned_forward_return_starts_at_next_open():
    close = np.asarray([[100.0], [110.0], [120.0], [132.0]], dtype=np.float32)
    open_ = np.asarray([[99.0], [105.0], [115.0], [130.0]], dtype=np.float32)
    returns = clean_stock_returns(close)
    result = forward_execution_log_returns(open_, close, returns, horizon=2)
    assert np.isclose(result[0, 0], np.log(120.0 / 105.0))
    assert np.isclose(result[1, 0], np.log(132.0 / 115.0))
    assert np.isnan(result[2, 0])


def test_execution_aligned_market_return_has_same_signal_window():
    close = np.asarray([[100.0, 200.0], [110.0, 220.0],
                        [120.0, 240.0], [132.0, 264.0]], dtype=np.float32)
    open_ = np.asarray([[99.0, 198.0], [105.0, 210.0],
                        [115.0, 230.0], [130.0, 260.0]], dtype=np.float32)
    returns = clean_stock_returns(close)
    result = forward_execution_market_log_returns(open_, close, returns, horizon=2)
    expected = np.log(120.0 / 105.0)
    assert np.isclose(result[0], expected)
    assert np.isfinite(result[1])
    assert np.isnan(result[2])


def test_stock_ranker_ignores_missing_theme_signals():
    import pandas as pd
    from kpl_theme_stock_lambdarank import usable_theme_signal_map

    signals = pd.DataFrame({
        "date": ["20240102", "20240103", "20240104"],
        "theme": ["机器人", np.nan, ""],
        "probability": [0.6, np.nan, 0.4],
    })
    assert usable_theme_signal_map(signals) == {"20240102": ("机器人", 0.6)}
    assert matured_train_days(1000, 10, lookback_sessions=0)[0] == 0


def test_matured_label_history_uses_only_completed_prior_horizons():
    outcomes = np.asarray([[1.0], [0.0], [1.0], [0.0], [1.0], [0.0]])
    valid = np.ones_like(outcomes, dtype=bool)
    history = matured_rolling_mean(outcomes, valid, window=2, horizon=2,
                                   min_fraction=0.5)
    # At t=2, only outcome 0 has completed its two-session forward window.
    assert np.isnan(history[:2]).all()
    assert history[2, 0] == 1.0
    # At t=3, outcomes from t=0 and t=1 are mature.
    assert history[3, 0] == 0.5
    # At t=4, outcomes from t=0 and t=1 are both mature.
    assert history[4, 0] == 0.5
    changed_future = outcomes.copy()
    changed_future[4:, 0] = 99.0
    changed = matured_rolling_mean(changed_future, valid, window=2, horizon=2,
                                   min_fraction=0.5)
    assert np.allclose(history[:5], changed[:5], equal_nan=True)


def test_feature_profiles_are_nested_without_target_leakage_fields():
    core = feature_names_for_profile("core")
    market = feature_names_for_profile("market")
    history = feature_names_for_profile("history")
    expanded = feature_names_for_profile("expanded")
    assert len(core) == 31
    assert set(core).issubset(market)
    assert set(core).issubset(history)
    assert set(market).issubset(expanded)
    assert set(history).issubset(expanded)
    assert not any(name.startswith("future_") for name in expanded)


def test_rolling_confidence_gate_uses_only_prior_scores():
    scores = np.asarray([0.1, 0.3, 0.9, 0.2, 0.8], dtype=np.float32)
    thresholds = rolling_past_quantile(scores, window=3, quantile=0.5, min_history=2)
    assert np.isnan(thresholds[:2]).all()
    assert np.isclose(thresholds[2], 0.2)
    assert np.isclose(thresholds[3], 0.3)
    changed_future = scores.copy()
    changed_future[3:] = [0.99, 0.01]
    changed_thresholds = rolling_past_quantile(
        changed_future, window=3, quantile=0.5, min_history=2)
    assert np.allclose(thresholds[:3], changed_thresholds[:3], equal_nan=True)


def test_precision_gate_metrics_report_selective_precision_and_recall():
    labels = np.asarray([1, 0, 1, 0], dtype=np.float32)
    scores = np.asarray([0.9, 0.8, 0.7, 0.6], dtype=np.float32)
    thresholds = np.asarray([0.75, 0.75, 0.75, 0.75], dtype=np.float32)
    metrics = precision_gate_metrics(labels, scores, thresholds, np.ones(4, dtype=bool))
    assert metrics["eligible_days"] == 4
    assert metrics["selected_days"] == 2
    assert metrics["coverage"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["baseline_top1_precision"] == 0.5


def test_sustainability_label_can_measure_absolute_continuation_without_market_filter():
    future_returns = np.asarray([[0.04, -0.01], [0.02, 0.01]], dtype=np.float32)
    future_market = np.asarray([0.01, 0.02], dtype=np.float32)
    future_breadth = np.asarray([[0.60, 0.80], [0.80, 0.80]], dtype=np.float32)

    relative = make_sustainability_labels(
        future_returns, future_market, future_breadth,
        require_market_outperformance=True)
    absolute = make_sustainability_labels(
        future_returns, future_market, future_breadth,
        require_market_outperformance=False)

    assert relative.tolist() == [[1.0, 0.0], [0.0, 0.0]]
    assert absolute.tolist() == [[1.0, 0.0], [1.0, 1.0]]


def test_sustainability_label_builder_rejects_mismatched_panel_shapes():
    with pytest.raises(ValueError, match="matching 2D"):
        make_sustainability_labels(
            np.zeros((2, 3)), np.zeros(2), np.zeros((2, 2)))


def test_factorized_sustainability_score_is_product_and_not_filled_for_invalid_rows():
    score = combine_sustainability_component_scores(
        np.asarray([0.9, 0.8, np.nan]), np.asarray([0.8, 0.5, 0.9]))
    assert np.allclose(score[:2], [0.72, 0.40])
    assert np.isnan(score[2])


def test_factorized_sustainability_score_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="matching shapes"):
        combine_sustainability_component_scores(np.asarray([0.5]), np.asarray([0.4, 0.3]))


def test_fixed_development_thresholds_do_not_use_holdout_labels():
    labels = np.asarray([0, 1, 0, 1, 1, 0], dtype=np.float32)
    scores = np.asarray([0.1, 0.8, 0.2, 0.7, 0.9, 0.6], dtype=np.float32)
    years = np.asarray([2022, 2022, 2023, 2023, 2024, 2024])
    rows = fixed_development_quantile_sweep(labels, scores, years, 2023, (0.5,))
    development = [row for row in rows if row["segment"] == "development"][0]
    holdout = [row for row in rows if row["segment"] == "holdout"][0]
    assert development["threshold"] == holdout["threshold"]
    changed = labels.copy()
    changed[4:] = 0.0
    changed_rows = fixed_development_quantile_sweep(changed, scores, years, 2023, (0.5,))
    changed_development = [row for row in changed_rows if row["segment"] == "development"][0]
    assert changed_development["threshold"] == development["threshold"]


def test_ranking_groups_match_valid_rows_per_day():
    flat_indices = np.asarray([0, 2, 4, 5, 7, 8, 11])
    assert ranking_group_sizes(flat_indices, n_themes=4).tolist() == [2, 3, 2]
    assert ranking_group_sizes(np.asarray([], dtype=np.int64), 4).size == 0


def test_mean_daily_rank_ic_skips_unmatured_and_ties_safely():
    predictions = np.asarray([[0.1, 0.9, 0.5], [0.1, 0.9, 0.5]])
    targets = np.asarray([[0.0, 1.0, 0.5], [1.0, 0.0, 0.5]])
    valid = np.asarray([[True, True, True], [False, False, False]])
    assert np.isclose(mean_daily_rank_ic(predictions, targets, valid), 1.0)


def test_mean_daily_auc_supports_raw_ranking_scores_and_unmatured_masks():
    predictions = np.asarray([[0.2, 1.4, -0.5, 0.1], [0.9, 0.8, 0.7, 0.6]])
    labels = np.asarray([[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
    valid = np.asarray([[True, True, True, True], [False, False, False, False]])
    assert np.isclose(mean_daily_auc(predictions, labels, valid), 0.75)


def test_rank_blend_normalizes_within_date_and_uses_only_common_theme_rows():
    left = np.asarray([
        ("20240101", "a", 0.9), ("20240101", "b", 0.5), ("20240101", "c", 0.1),
        ("20240102", "a", 0.2),
    ], dtype=object)
    right = np.asarray([
        ("20240101", "a", 1000.0), ("20240101", "b", 0.0), ("20240101", "c", -1000.0),
        ("20240102", "b", 0.4),
    ], dtype=object)
    left_frame = pd.DataFrame(left, columns=["date", "theme", "score"])
    right_frame = pd.DataFrame(right, columns=["date", "theme", "score"])
    left_frame["score"] = left_frame["score"].astype(float)
    right_frame["score"] = right_frame["score"].astype(float)
    paired, daily = blend_score_frames(left_frame, right_frame)
    assert len(paired) == 3
    assert daily.to_dict("records") == [{"date": "20240101", "theme": "a", "probability": 1.0}]
    _, classifier_weighted = blend_score_frames(left_frame, right_frame, left_weight=0.75)
    assert classifier_weighted.iloc[0]["theme"] == "a"


def test_stock_rank_features_at_signal_day_do_not_use_future_returns_or_prices():
    rng = np.random.default_rng(2026)
    n_days, n_stocks, signal_day = 180, 8, 120
    daily = rng.normal(0.0005, 0.012, (n_days - 1, n_stocks)).astype(np.float32)
    close = np.ones((n_days, n_stocks), dtype=np.float32) * 20.0
    close[1:] = close[0] * np.cumprod(1.0 + daily, axis=0)
    returns = clean_stock_returns(close)
    amount = np.full_like(close, 10_000_000)
    original = build_stock_panel(returns, close, amount, horizon=5)

    changed_returns = returns.copy()
    changed_returns[signal_day + 1:, 0] = 0.20
    changed_close = close.copy()
    changed_close[signal_day + 1:, 0] *= 3.0
    changed = build_stock_panel(changed_returns, changed_close, amount, horizon=5)
    assert np.allclose(original[0][signal_day], changed[0][signal_day], equal_nan=True)
    assert not np.isclose(original[2][signal_day, 0], changed[2][signal_day, 0])


def test_external_stock_ranker_only_returns_members_of_selected_theme():
    score_map = {
        ("20240102", "theme-a"): {1: 0.7, 3: 0.9, 8: 1.0},
    }
    indices, scores = external_member_candidates(
        score_map, "20240102", "theme-a", member_indices=[1, 3, 5])
    assert indices.tolist() == [1, 3]
    assert scores.tolist() == [0.7, 0.9]
    assert external_member_candidates(score_map, "20240102", "theme-b", [1, 3])[0].size == 0


def test_theme_features_at_signal_close_do_not_use_future_prices():
    prices = _synthetic_prices()
    membership = csr_matrix(np.array([
        [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
    ], dtype=np.float32))
    original = aggregate_panel(np.arange(100), ["a", "b"], [str(i) for i in range(10)],
                               membership, prices)
    altered = {key: value.copy() for key, value in prices.items()}
    altered["close"][71:, :5] *= 1.20
    changed = aggregate_panel(np.arange(100), ["a", "b"], [str(i) for i in range(10)],
                              membership, altered)
    assert np.allclose(original[1][70], changed[1][70], equal_nan=True)
    assert original[1].shape[2] == len(__import__(
        "kpl_theme_ml_walkforward").FEATURE_NAMES)
    assert not np.isclose(original[5]["future_ret"][70, 0],
                          changed[5]["future_ret"][70, 0])


def test_calendar_gap_detector_flags_missing_history():
    dates = np.asarray(["20250515", "20250516", "20260105", "20260106"])
    assert calendar_gaps(dates) == [("20250516", "20260105", 234)]


def test_stop_loss_path_exits_at_stop_and_keeps_remaining_days_in_cash():
    open_ = np.asarray([[100.0], [100.0], [100.0], [100.0]])
    low = np.asarray([[99.0], [95.0], [91.0], [98.0]])
    close = np.asarray([[100.0], [101.0], [99.0], [99.0]])
    path, active = one_position_daily_returns(
        open_, low, close, 100.0, 1, 3, 0, 0.08, 0.0, 0.0, 0.0)
    assert np.isclose(np.prod(1.0 + path), 0.92)
    assert np.allclose(path[2:], 0.0)
    assert active.tolist() == [True, True, False]


def test_unexecutable_entry_is_distinct_from_future_position_data_failure():
    open_ = np.asarray([[100.0], [np.nan], [100.0]])
    low = np.asarray([[99.0], [99.0], [99.0]])
    close = np.asarray([[100.0], [100.0], [100.0]])
    assert one_position_daily_returns(
        open_, low, close, 100.0, 1, 2, 0, 0.02, 0.0, 0.0, 0.0) is None

    open_[1, 0] = 100.0
    close[2, 0] = 140.0
    with pytest.raises(PositionDataError, match="exceeds 35%"):
        one_position_daily_returns(
            open_, low, close, 100.0, 1, 2, 0, 0.02, 0.0, 0.0, 0.0)


def test_rebalance_schedule_does_not_shift_when_signal_day_is_missing():
    dates = [f"2020010{day}" for day in range(1, 8)]
    signals = {date: ("theme", 0.5) for date in dates if date != "20200102"}
    assert scheduled_signal_dates(dates, signals, "20200101", "20200107", 3) == [
        "20200101", "20200104", "20200107"
    ]


def test_stock_scores_at_signal_date_do_not_use_future_data():
    rng = np.random.default_rng(19)
    n_days, n_stocks, signal_day = 100, 4, 75
    returns = rng.normal(0.001, 0.015, (n_days, n_stocks)).astype(np.float32)
    close = (20.0 * np.cumprod(1.0 + returns, axis=0)).astype(np.float32)
    amount = np.full_like(close, 10_000_000)
    original = stock_scores(0, signal_day, list(range(n_stocks)), close, returns, amount)
    assert {
        "momentum_20d", "risk_adjusted_20d", "momentum_60d_skip5",
        "momentum_60d_skip5_raw", "risk_adjusted_60d_skip5",
        "low_volatility_20d", "liquidity_20d",
        "momentum_liquidity",
    }.issubset(original)

    changed_close = close.copy()
    changed_returns = returns.copy()
    changed_amount = amount.copy()
    changed_close[signal_day + 1:] *= 4.0
    changed_returns[signal_day + 1:] = 0.5
    changed_amount[signal_day + 1:] *= 100.0
    changed = stock_scores(0, signal_day, list(range(n_stocks)),
                           changed_close, changed_returns, changed_amount)

    assert original.keys() == changed.keys()
    for method in original:
        assert np.array_equal(original[method][0], changed[method][0])
        assert np.allclose(original[method][1], changed[method][1], equal_nan=True)


def test_loss_cooldown_skips_only_the_configured_future_signal_slots():
    # A completed loss is applied only when its scheduled exit date arrives.
    remaining = apply_realized_loss_outcomes(0, [], 2)
    assert remaining == 0
    remaining = apply_realized_loss_outcomes(remaining, [-0.01], 2)
    remaining, skip = consume_loss_cooldown(remaining)
    assert (remaining, skip) == (1, True)
    remaining, skip = consume_loss_cooldown(remaining)
    assert (remaining, skip) == (0, True)
    assert consume_loss_cooldown(remaining) == (0, False)


def test_winning_trade_does_not_arm_loss_cooldown():
    assert apply_realized_loss_outcomes(0, [0.02], 3) == 0


def test_inverse_volatility_weights_use_only_supplied_trailing_values():
    equal = portfolio_weights([0.01, 0.02], "equal")
    inverse = portfolio_weights([0.01, 0.02], "inverse_vol")
    assert np.allclose(equal, [0.5, 0.5])
    assert np.isclose(inverse.sum(), 1.0)
    assert inverse[0] > inverse[1]


def test_rolling_quantile_uses_only_prior_observations():
    values = np.linspace(-0.2, 0.2, 400)
    changed = values.copy()
    changed[301:] = 10.0
    original_threshold = trailing_series_quantile(values, 0.7)
    changed_threshold = trailing_series_quantile(changed, 0.7)
    assert np.isclose(original_threshold[300], changed_threshold[300])
    assert np.isclose(original_threshold[301], changed_threshold[301])
    assert not np.isclose(original_threshold[399], changed_threshold[399])


def test_hot_state_uses_only_the_trailing_signal_window():
    theme = np.asarray([[0.01], [0.01], [0.01], [0.01], [0.01],
                        [-0.20], [-0.20]], dtype=np.float32)
    market = np.zeros(len(theme), dtype=np.float32)
    breadth = np.full_like(theme, 0.80)
    counts = np.full_like(theme, 10.0)
    original = build_hot_state(theme, market, breadth, counts, window=3,
                               breadth_floor=0.52)

    changed = theme.copy()
    changed[4:] = 0.50
    altered = build_hot_state(changed, market, breadth, counts, window=3,
                              breadth_floor=0.52)
    assert np.array_equal(original[0][3], altered[0][3])
    assert np.all(original[1][3])


def test_persistence_labels_require_current_and_every_future_hot_state():
    hot = np.asarray([[True], [True], [True], [False], [True], [True]], dtype=bool)
    valid = np.ones_like(hot, dtype=bool)
    features = np.ones_like(hot, dtype=bool)
    labels, masks = build_persistence_labels(hot, valid, features, (2, 3))
    assert masks[2][0, 0] and labels[2][0, 0] == 1.0
    assert masks[3][0, 0] and labels[3][0, 0] == 0.0
    assert labels[2][1, 0] == 0.0


def test_future_hot_duration_is_censored_when_future_state_is_incomplete():
    hot = np.asarray([[True], [True], [True], [False], [True], [True]], dtype=bool)
    valid = np.ones_like(hot, dtype=bool)
    features = np.ones_like(hot, dtype=bool)
    duration = future_hot_duration(hot, valid, features, max_horizon=3)
    assert duration[0, 0] == 2.0

    incomplete = valid.copy()
    incomplete[2, 0] = False
    censored = future_hot_duration(hot, incomplete, features, max_horizon=3)
    assert np.isnan(censored[0, 0])


def test_monotone_survival_preserves_missing_scores_and_orders_complete_rows():
    scores = np.asarray([[[0.8, 0.9, 0.7],
                          [np.nan, 0.6, 0.5]]], dtype=np.float32)
    result = monotone_survival(scores)
    assert np.allclose(result[0, 0], [0.8, 0.8, 0.7])
    assert np.isnan(result[0, 1, 0])
    assert np.allclose(result[0, 1, 1:], [0.6, 0.5])


def test_sustainable_label_allows_a_short_cooling_period_but_checks_window_quality():
    hot = np.asarray([[True], [True], [False], [True], [True], [False]], dtype=bool)
    state_valid = np.ones_like(hot, dtype=bool)
    feature_valid = np.ones_like(hot, dtype=bool)
    theme_returns = np.asarray([[0.01], [0.02], [-0.005], [0.02], [0.02],
                                [-0.01]], dtype=np.float32)
    market_returns = np.zeros(len(hot), dtype=np.float32)
    breadth = np.full_like(theme_returns, 0.70)
    labels, masks = build_sustainable_labels(
        hot, state_valid, feature_valid, theme_returns, market_returns, breadth,
        (3,), occupancy_floor=2 / 3, breadth_floor=0.52,
        positive_day_floor=1 / 3)
    assert masks[3][0, 0]
    assert labels[3][0, 0] == 1.0


def test_sustainable_duration_labels_are_nested_across_odd_checkpoints():
    hot = np.ones((7, 1), dtype=bool)
    state_valid = np.ones_like(hot)
    feature_valid = np.ones_like(hot)
    theme_returns = np.asarray([[0.0], [0.10], [0.10], [0.10],
                                [-0.20], [-0.20], [0.0]], dtype=np.float32)
    market_returns = np.zeros(7, dtype=np.float32)
    breadth = np.full_like(theme_returns, 0.70)
    labels, masks = build_sustainable_labels(
        hot, state_valid, feature_valid, theme_returns, market_returns, breadth,
        (3, 5), occupancy_floor=0.60, breadth_floor=0.52,
        positive_day_floor=0.50)
    assert masks[3][0, 0] and masks[5][0, 0]
    assert labels[3][0, 0] == 1.0
    assert labels[5][0, 0] == 0.0


def test_episode_labels_tolerate_one_cold_day_and_exit_after_two():
    hot = np.asarray([[True], [False], [True], [False], [False],
                      [True], [True]], dtype=bool)
    valid = np.ones_like(hot)
    labels, masks = build_episode_persistence_labels(
        hot, valid, valid, (1, 3, 5), cold_exit_streak=2)
    assert masks[1][0, 0] and labels[1][0, 0] == 1.0
    assert masks[3][0, 0] and labels[3][0, 0] == 1.0
    assert masks[5][0, 0] and labels[5][0, 0] == 0.0


def test_episode_labels_right_censor_unresolved_invalid_followup():
    hot = np.asarray([[True], [True], [True], [True], [True]], dtype=bool)
    valid = np.ones_like(hot)
    valid[3, 0] = False
    labels, masks = build_episode_persistence_labels(
        hot, valid, np.ones_like(hot), (1, 3), cold_exit_streak=2)
    assert masks[1][0, 0] and labels[1][0, 0] == 1.0
    assert not masks[3][0, 0]


def test_episode_entries_require_confirmed_cold_exit():
    hot = np.asarray([[False], [True], [False], [True], [False], [False],
                      [True]], dtype=bool)
    valid = np.ones_like(hot)
    entries = build_episode_entry_state(hot, valid, cold_exit_streak=2)
    assert entries[:, 0].tolist() == [False, False, False, False, False, False, True]


def test_episode_exit_remains_observed_after_later_data_gap():
    hot = np.asarray([[True], [False], [False], [True], [True]], dtype=bool)
    valid = np.ones_like(hot)
    valid[3, 0] = False
    labels, masks = build_episode_persistence_labels(
        hot, valid, np.ones_like(hot), (3, 5), cold_exit_streak=2)
    assert masks[3][0, 0] and labels[3][0, 0] == 0.0
    assert masks[5][0, 0] and labels[5][0, 0] == 0.0


def test_duration_horizons_are_odd_and_normalized():
    assert validate_duration_horizons([5, 1, 3, 3]) == (1, 3, 5)
    with pytest.raises(ValueError, match="odd"):
        validate_duration_horizons([1, 2, 3])


def test_episode_risk_set_stops_on_confirmed_exit_and_tracks_elapsed_time():
    hot = np.asarray([[True], [True], [False], [False], [True]], dtype=bool)
    valid = np.ones_like(hot)
    candidates = np.zeros_like(hot)
    candidates[0, 0] = True
    features = np.arange(10, dtype=np.float32).reshape(5, 1, 2)
    x, y, signal_days = build_episode_risk_set(
        features, hot, valid, candidates, max_followup=4, cold_exit_streak=2)
    assert y.tolist() == [0, 0, 1]
    assert x[:, -3].tolist() == [1.0, 2.0, 3.0]
    assert signal_days.tolist() == [0, 0, 0]


def test_episode_risk_set_censors_invalid_followup_without_fake_exit():
    hot = np.asarray([[True], [False], [False], [True]], dtype=bool)
    valid = np.ones_like(hot)
    valid[2, 0] = False
    candidates = np.zeros_like(hot)
    candidates[0, 0] = True
    features = np.ones((4, 1, 2), dtype=np.float32)
    _, y, _ = build_episode_risk_set(
        features, hot, valid, candidates, max_followup=3, cold_exit_streak=2)
    assert y.tolist() == [0]


def test_survival_curve_is_monotone_product_of_daily_hazards():
    result = survival_from_hazard(np.asarray([[0.2, 0.3, 0.4],
                                              [0.0, 1.0, 0.5]], dtype=np.float32))
    assert np.allclose(result[0], [0.8, 0.56, 0.336])
    assert np.allclose(result[1], [1.0, 0.0, 0.0])
    assert np.all(np.diff(result, axis=1) <= 0)


def test_top1_baseline_uses_same_candidate_pool_as_selected_theme():
    labels = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    scores = np.asarray([[0.9, 0.8, 0.7], [0.9, 0.8, 0.7]])
    candidates = np.asarray([[True, False, False], [False, True, False]])
    outcome_valid = np.ones_like(candidates)
    metrics = _top1_metrics(labels, scores, candidates, outcome_valid)
    assert metrics["precision"] == 1.0
    assert metrics["baseline_rate"] == 1.0


def test_duration_buckets_use_the_longest_passing_nested_event():
    labels = {
        5: np.asarray([[1.0], [0.0]], dtype=np.float32),
        10: np.asarray([[1.0], [0.0]], dtype=np.float32),
        20: np.asarray([[0.0], [0.0]], dtype=np.float32),
    }
    valid = {h: np.ones((2, 1), dtype=bool) for h in labels}
    buckets = duration_buckets_from_labels(labels, valid, (5, 10, 20))
    assert buckets[:, 0].tolist() == [10.0, 0.0]


def test_duration_features_are_causal_and_history_is_delayed_until_maturity():
    hot = np.asarray([[False], [True], [True], [False], [True], [True]], dtype=bool)
    valid = np.ones_like(hot, dtype=bool)
    ret = np.asarray([[0.0], [0.02], [0.03], [-0.01], [0.02], [0.03]], dtype=np.float32)
    breadth = np.full_like(ret, 0.7)
    original = build_duration_features(hot, valid, ret, breadth)
    changed = ret.copy()
    changed[4:] = 0.9
    altered = build_duration_features(hot, valid, changed, breadth)
    assert np.allclose(original[:4], altered[:4], equal_nan=True)

    labels = {2: np.asarray([[0.0], [1.0], [0.0], [1.0], [0.0], [1.0]])}
    labels_valid = {2: np.ones_like(labels[2], dtype=bool)}
    history = build_duration_history_features(labels, labels_valid, (2,), (3,))
    assert np.isnan(history[0, 0])
    assert np.isnan(history[1, 0])
    assert np.isfinite(history[3, 0])


def test_static_theme_embedding_loader_preserves_missing_themes(tmp_path):
    path = tmp_path / "theme_embeddings.json"
    path.write_text('{"a": [1.0, 2.0]}', encoding="utf-8")
    result = load_theme_embedding_features(["a", "missing"], path)
    assert result.shape == (2, 2)
    assert np.allclose(result[0], [1.0, 2.0])
    assert np.isnan(result[1]).all()


def test_candidate_entry_mode_only_keeps_causal_cold_to_hot_transitions():
    hot = np.asarray([[False, False], [True, False], [True, True],
                      [False, True], [True, True]], dtype=bool)
    valid = np.ones_like(hot, dtype=bool)
    entries = build_candidate_state(hot, valid, "entries")
    assert entries.tolist() == [
        [False, False], [True, False], [False, True],
        [False, False], [True, False]
    ]
