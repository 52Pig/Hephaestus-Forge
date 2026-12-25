import pytest

from src.position_manage.evaluation.baseline_metrics import check_stage1a_gates, summarize_daily_records
from scripts.position_manage.build_stage1a_report import fill_key, incomplete_report, read_capacity


def _row(day, nav, active=.1, filled=.05):
    return {"trade_date": day, "decision_id": day, "nav_after": nav,
            "nav_reference_before": 100000 if day == "2026-01-02" else 101000 if day == "2026-01-03" else 100000,
            "reward_nav_return": nav / (100000 if day == "2026-01-02" else 101000 if day == "2026-01-03" else 100000) - 1,
            "execution_risk_metrics": {"active_turnover": active, "filled_turnover": filled,
                "submitted_turnover": filled,
                "adv_participation_by_symbol": {}},
            "projection_constraints": {"industry_by_symbol": {}},
            "actual_positions_after": {}, "fills": [], "unfilled": [], "deferred": [],
            "t1_blocked": [], "limit_blocked": []}


def test_summary_is_deterministic_and_uses_nav_path_for_drawdown():
    result = summarize_daily_records([_row("2026-01-03", 100000), _row("2026-01-02", 101000),
                                      _row("2026-01-04", 99000)])
    assert result["start_trade_date"] == "2026-01-02"
    assert result["max_drawdown"] == pytest.approx(1 - 99000 / 101000, abs=1e-12)
    assert result["session_count"] == 3
    assert result["daily_simple_returns"][0] == pytest.approx(.01)


def test_missing_fill_evidence_fails_gate():
    result = summarize_daily_records([{"trade_date": "2026-01-01", "nav_after": 100000,
                                       "nav_reference_before": 100000, "reward_nav_return": 0,
                                       "execution_risk_metrics": {"active_turnover": 0, "filled_turnover": 0,
                                                                   "submitted_turnover": 0,
                                                                   "adv_participation_by_symbol": {}},
                                       "projection_constraints": {"industry_by_symbol": {}},
                                       "actual_positions_after": {}, "fills": [], "unfilled": [], "deferred": [],
                                       "t1_blocked": [], "limit_blocked": []}])
    gate = check_stage1a_gates(result)
    assert gate["status"] == "INCOMPLETE"
    assert gate["checks"]["min_fill_ratio"] is False


def test_paired_bootstrap_is_reproducible():
    from src.position_manage.evaluation.baseline_metrics import paired_moving_block_bootstrap

    a = [.001, -.002, .003, .001] * 5
    b = [0.0, -.001, .001, 0.0] * 5
    first = paired_moving_block_bootstrap(a, b, block_length=4, resamples=100, seed=7)
    second = paired_moving_block_bootstrap(a, b, block_length=4, resamples=100, seed=7)
    assert first == second


def test_capacity_attribution_must_match_originating_order_fill(tmp_path):
    import json

    record = {"decision_id": "d1", "trade_date": "2026-01-02",
              "target_positions": {"600000.SH": 100}, "actual_positions_before": {}}
    order = {"order_id": "o1", "symbol": "600000.SH", "side": "BUY",
             "submitted_at": "2026-01-02T09:30:00+08:00"}
    fill = {"order_id": "o1", "symbol": "600000.SH", "side": "BUY", "qty": 100,
            "price": 10.0, "fill_time": "2026-01-02T09:31:00+08:00", "trade_date": "2026-01-02"}
    key = fill_key(fill)
    row = {"schema_version": "stage1a_capacity_attribution/1.0.0",
           "target_gap_id": "d1|600000.SH|BUY|100", "origin_decision_id": "d1",
           "origin_trade_date": "2026-01-02", "symbol": "600000.SH", "side": "BUY",
           "eligible_target_gap_shares": 100, "origin_reference_price_raw": 10,
           "eligible_target_gap_notional": 1000, "matched_filled_notional": 1000,
           "matched_fills": [{"fill_key": key, "order_id": "o1", "quantity": 100}]}
    path = tmp_path / "capacity.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    result = read_capacity(path, {"d1": record}, {key: fill}, {"o1": order})
    assert result["fill_ratio"] == 1
    row["target_gap_id"] = "d1|600000.SH|SELL|-100"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="target_gap_id"):
        read_capacity(path, {"d1": record}, {key: fill}, {"o1": order})


def test_blocked_manifest_reports_incomplete_instead_of_raising():
    from pathlib import Path

    manifest = Path(__file__).resolve().parents[1] / "examples" / "stage1a_manifest.template.json"
    report = incomplete_report(manifest, "blocked evidence")
    assert report["status"] == "INCOMPLETE"
    assert set(report["scenario_results"]) == {"base", "cost_stress", "capacity_stress", "combined_severe"}
    assert any("REPLACE_CANDIDATE.jsonl" in reason for reason in report["incomplete_reasons"])
