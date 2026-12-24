import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run_rolling_policy_optimizer import (  # noqa: E402
    Candidate,
    PointInTimeBarProvider,
    calibration_bounds,
    candidate_grid,
    partition_signal_file,
    point_in_time_market_regime,
    selection_key,
    score_day,
    target_checks,
)


def test_candidate_grid_is_fixed_and_uses_common_portfolio_shape():
    candidates = candidate_grid()
    assert len(candidates) == len({candidate.name for candidate in candidates})
    assert len(candidates) == 160
    assert {candidate.top_k for candidate in candidates} == {5, 10}
    assert {candidate.keep_rank for candidate in candidates} == {10, 20}
    assert {candidate.rebalance_every for candidate in candidates} == {5, 10}
    assert {candidate.industry_mode for candidate in candidates} == {
        "none", "sector_momentum"
    }
    assert {candidate.exposure_mode for candidate in candidates} == {
        "none", "portfolio_drawdown", "daily_defensive",
        "combined_market_drawdown",
    }
    assert all(candidate.rebalance_every % 5 == 0 for candidate in candidates)


def test_selection_key_uses_calibration_only_and_prefers_target_distance():
    safe = {"annualized_return": 0.20, "max_drawdown": -0.10, "sharpe": 0.90}
    risky = {"annualized_return": 0.25, "max_drawdown": -0.30, "sharpe": 0.95}
    safe_row = {"candidate": {"name": "safe"}, "calibration": safe}
    risky_row = {"candidate": {"name": "risky"}, "calibration": risky,
                 "out_of_sample": {"annualized_return": 9.0,
                                    "max_drawdown": 0.0, "sharpe": 9.0}}
    # The out-of-sample values must not influence the ordering.
    assert selection_key(safe_row) < selection_key(risky_row)


def test_target_checks_are_strict():
    assert target_checks({"annualized_return": .3001,
                          "max_drawdown": -.1199, "sharpe": 1.0001}) == {
        "annualized_return_gt_30pct": True,
        "max_drawdown_lt_12pct": True,
        "sharpe_gt_1": True,
    }
    assert not all(target_checks({"annualized_return": .30,
                                  "max_drawdown": -.12, "sharpe": 1.0}).values())


def test_point_in_time_candidate_does_not_accept_future_fields():
    # This guards the shape consumed by score_day: candidates carry policy
    # parameters, never a future return/label or a test-period metric.
    candidate = candidate_grid()[1]
    payload = json.loads(json.dumps(candidate.__dict__))
    assert not any("future" in key.lower() or "label" in key.lower()
                   for key in payload)
    assert np.isfinite(candidate.base_weight)


def test_positive_trend_filter_excludes_nonpositive_signal_date_momentum():
    day = {"date": "20200103", "signal_date": "20200102",
           "codes": ["A", "B", "C"], "scores": [3.0, 2.0, 1.0]}
    candidate = Candidate("positive_trend", size_weight=0.5,
                          momentum_weight=0.2, size_direction="large",
                          positive_trend_only=True)
    scored = score_day(day, candidate,
                       market_caps={"A": 100.0, "B": 200.0, "C": 300.0},
                       momentum={"A": 0.2, "B": 0.0, "C": -0.1})
    assert np.isfinite(scored["scores"][0])
    assert np.isnan(scored["scores"][1])
    assert np.isnan(scored["scores"][2])


def test_market_regime_uses_signal_date_and_older_closes_only(tmp_path: Path):
    (tmp_path / "close").mkdir()
    dates = [f"date_{index:02d}" for index in range(22)]
    for index in (0, 20, 21):
        (tmp_path / f"{dates[index]}_codes.json").write_text(
            json.dumps(["A", "B", "C"]), encoding="utf-8")
    np.save(tmp_path / "close" / f"{dates[0]}.npy", np.asarray([10., 20., 5.]))
    np.save(tmp_path / "close" / f"{dates[20]}.npy", np.asarray([11., 18., 5.]))
    # This deliberately extreme future observation must not affect index 20.
    np.save(tmp_path / "close" / f"{dates[21]}.npy", np.asarray([100., 1., 100.]))

    regime = point_in_time_market_regime(tmp_path, dates, index=20)
    assert regime["return_20"] == 0.0
    assert regime["breadth_20"] == 1.0 / 3.0
    assert regime["count"] == 3


def test_factor_refresh_boundary_is_declared_in_source():
    source = Path(__file__).with_name("run_rolling_policy_optimizer.py").read_text(
        encoding="utf-8")
    assert "active.name != last_scored_policy" in source


def test_calibration_window_ends_before_test_year():
    assert calibration_bounds(2021) == ("20170703", "20201231")


def test_signal_partition_reuses_source_and_keeps_years_separate(tmp_path: Path):
    source = tmp_path / "signals.jsonl"
    source.write_text(
        '{"date":"20191231","codes":[],"scores":[]}\n'
        '{"date":"20200102","codes":[],"scores":[]}\n',
        encoding="utf-8",
    )
    partition = partition_signal_file(source, tmp_path / "partitioned")
    assert json.loads((partition / "signal_manifest.json").read_text())[
        "rows_by_year"] == {"2019": 1, "2020": 1}
    assert (partition / "signals_2019.jsonl").read_text().startswith(
        '{"date":"20191231"')
    assert partition_signal_file(source, partition) == partition


def test_open_bar_provider_does_not_use_close_or_intraday_extremes(tmp_path: Path):
    for field in ("open", "close", "open_volume", "limit_up", "limit_down"):
        (tmp_path / field).mkdir()
    (tmp_path / "dates.json").write_text(
        json.dumps(["20200101", "20200102"]), encoding="utf-8")
    for date in ("20200101", "20200102"):
        (tmp_path / f"{date}_codes.json").write_text(
            json.dumps(["A"]), encoding="utf-8")
    arrays = {
        ("close", "20200101"): [10.0],
        ("open", "20200102"): [11.0],
        ("close", "20200102"): [0.0],
        ("open_volume", "20200102"): [5000],
        ("limit_up", "20200102"): [12.0],
        ("limit_down", "20200102"): [9.0],
    }
    for (field, date), values in arrays.items():
        np.save(tmp_path / field / f"{date}.npy", np.asarray(values))
    bar = PointInTimeBarProvider(
        tmp_path, ["20200101", "20200102"]
    ).for_signal("20200101", "20200102")({"A"})["A"]
    assert bar.open == 11.0
    assert bar.close == 0.0
    assert bar.high == 11.0 and bar.low == 11.0
    assert bar.volume == 5000
    assert bar.suspended is False
