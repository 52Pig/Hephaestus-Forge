from datetime import date

import pytest

from data.common.rl_snapshot import MarketSnapshot, select_liquidity_candidates


def _row(symbol="000001.SZ", industry="Bank"):
    return {
        "symbol": symbol,
        "industry": industry,
        "listed": True,
        "is_st": False,
        "is_suspended": False,
        "is_delisted": False,
        "raw_open": 10,
        "raw_high": 11,
        "raw_low": 9,
        "raw_close": 10.5,
        "raw_volume_shares": 1000,
        "raw_amount_cny": 10500,
        "previous_raw_close": 10,
        "upper_limit_raw": 11,
        "lower_limit_raw": 9,
        "lot_size": 100,
        "adv20_raw_amount_cny": 100000,
        "feature_adjustment_factor": None,
        "features": [0.1, 0.2],
        "source_updated_at": "2024-01-02T15:00:00+08:00",
    }


def test_market_snapshot_roundtrip_and_hash_verification(tmp_path):
    snapshot = MarketSnapshot.build(
        trade_date=date(2024, 1, 2),
        decision_time="2024-01-02T15:00:00+08:00",
        feature_cutoff_time="2024-01-02T15:00:00+08:00",
        source_version="source-v1", calendar_version="calendar-v1",
        universe_snapshot_id="universe-1", rows=[_row()],
    )
    path = tmp_path / "snapshot.json"
    snapshot.save(str(path))

    restored = MarketSnapshot.load(str(path))
    assert restored.snapshot_hash == snapshot.snapshot_hash
    assert restored.to_dict()["rows"][0]["symbol"] == "000001.SZ"

    text = path.read_text(encoding="utf-8").replace("100000", "100001")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        MarketSnapshot.load(str(path))


def test_candidate_selection_requires_adv_and_retains_existing_holdings():
    rows = [_row("000001.SZ"), _row("000002.SZ", "Tech")]
    snapshot = MarketSnapshot.build(
        trade_date=date(2024, 1, 2),
        decision_time="2024-01-02T15:00:00+08:00",
        feature_cutoff_time="2024-01-02T15:00:00+08:00",
        source_version="source-v1", calendar_version="calendar-v1",
        universe_snapshot_id="universe-1", rows=rows,
    )
    assert select_liquidity_candidates(snapshot, max_candidates=1,
                                       existing_holdings=["000002.SZ"]) == (
                                           "000001.SZ", "000002.SZ")


def test_market_snapshot_rejects_source_update_after_feature_cutoff():
    row = _row()
    row["source_updated_at"] = "2024-01-02T15:00:01+08:00"
    with pytest.raises(ValueError, match="after feature cutoff"):
        MarketSnapshot.build(
            trade_date=date(2024, 1, 2),
            decision_time="2024-01-02T15:05:00+08:00",
            feature_cutoff_time="2024-01-02T15:00:00+08:00",
            source_version="source-v1", calendar_version="calendar-v1",
            universe_snapshot_id="universe-1", rows=[row],
        )


def test_market_snapshot_loader_rejects_unknown_price_basis(tmp_path):
    snapshot = MarketSnapshot.build(
        trade_date=date(2024, 1, 2),
        decision_time="2024-01-02T15:00:00+08:00",
        feature_cutoff_time="2024-01-02T15:00:00+08:00",
        source_version="source-v1", calendar_version="calendar-v1",
        universe_snapshot_id="universe-1", rows=[_row()],
    )
    path = tmp_path / "snapshot.json"
    snapshot.save(str(path))
    payload = path.read_text(encoding="utf-8").replace(
        "raw_execution_adjusted_features", "adjusted_execution_prices")
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match="price_basis"):
        MarketSnapshot.load(str(path), verify_hash=False)


@pytest.mark.parametrize("field,value,error", [
    ("features", "0.1", "features"),
    ("lot_size", 100.5, "lot_size"),
])
def test_security_snapshot_rejects_ambiguous_structural_fields(field, value, error):
    row = _row()
    row[field] = value
    with pytest.raises((TypeError, ValueError), match=error):
        MarketSnapshot.build(
            trade_date=date(2024, 1, 2),
            decision_time="2024-01-02T15:00:00+08:00",
            feature_cutoff_time="2024-01-02T15:00:00+08:00",
            source_version="source-v1", calendar_version="calendar-v1",
            universe_snapshot_id="universe-1", rows=[row],
        )

