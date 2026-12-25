import json

import pytest

from data.common.daily_bar_loader import load_daily_bar_csv, write_quarantine_report
from data.common.market_data_contract import MarketDataContractError


HEADER = "date,open,high,low,close,volume,amount,adj_factor\n"


def test_loader_quarantines_bad_rows_without_zero_filling(tmp_path):
    path = tmp_path / "000001.csv"
    path.write_text(
        HEADER +
        "20240102,10,11,9,10.5,100,1050,1.0\n"
        "20240103,10,11,9,10,100,1000,1.0\n"
        "20240104,10,11,9,10,bad,1000,\n"
        "20240103,10,11,9,10,100,1000,1.0\n",
        encoding="utf-8",
    )

    result = load_daily_bar_csv(path, symbol="000001.SZ")

    assert result.status == "QUARANTINED"
    assert len(result.bars) == 2
    assert result.bars[0].volume_shares == 100
    assert len(result.quarantined) == 2
    assert result.quarantined[0].row_number == 4
    assert "invalid volume" in result.quarantined[0].reason
    assert result.quarantined[1].row_number == 5
    assert "duplicate" in result.quarantined[1].reason
    assert result.source_hash.startswith("sha256:")
    with pytest.raises(MarketDataContractError, match="quarantined"):
        result.require_clean()


def test_loader_requires_exchange_qualified_symbol(tmp_path):
    path = tmp_path / "000007.csv"
    path.write_text(HEADER + "20240102,10,11,9,10.5,100,1050,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exchange-qualified"):
        load_daily_bar_csv(path, symbol="000007")


def test_loader_strict_mode_fails_closed(tmp_path):
    path = tmp_path / "000002.csv"
    path.write_text(HEADER + "20240102,10,9,8,8.5,100,900,1\n", encoding="utf-8")

    with pytest.raises(MarketDataContractError, match="OHLC"):
        load_daily_bar_csv(path, symbol="000002.SZ", strict=True)


def test_loader_quarantines_missing_columns(tmp_path):
    path = tmp_path / "000005.csv"
    path.write_text("date,close\n20240102,10\n", encoding="utf-8")

    result = load_daily_bar_csv(path, symbol="000005.SZ")

    assert result.status == "QUARANTINED"
    assert result.bars == ()
    assert result.quarantined[0].row_number == 1
    assert "missing required columns" in result.quarantined[0].reason


def test_quarantine_report_is_atomic_and_json_safe(tmp_path):
    path = tmp_path / "000003.csv"
    report = tmp_path / "audit" / "000003.json"
    path.write_text(HEADER + "20240102,10,11,9,10.5,100,1050,1\n", encoding="utf-8")
    result = load_daily_bar_csv(path, symbol="000003.SZ")

    write_quarantine_report(result, report)
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["status"] == "PASS"
    assert payload["bar_count"] == 1
    assert not report.with_suffix(report.suffix + ".tmp").exists()
    assert len(result.require_clean()) == 1
    with pytest.raises(ValueError, match="must not overwrite"):
        write_quarantine_report(result, path)


def test_loader_quarantines_non_monotonic_dates(tmp_path):
    path = tmp_path / "000004.csv"
    path.write_text(
        HEADER +
        "20240103,10,11,9,10.5,100,1050,1\n"
        "20240102,10,11,9,10.5,100,1050,1\n",
        encoding="utf-8",
    )

    result = load_daily_bar_csv(path, symbol="000004.SZ")

    assert len(result.bars) == 1
    assert result.quarantined[0].row_number == 3
    assert "monotonic" in result.quarantined[0].reason


def test_loader_does_not_accept_second_copy_after_bad_row(tmp_path):
    path = tmp_path / "000006.csv"
    path.write_text(
        HEADER +
        "20240102,10,11,9,10.5,bad,1050,1\n"
        "20240102,10,11,9,10.5,100,1050,1\n",
        encoding="utf-8",
    )

    result = load_daily_bar_csv(path, symbol="000006.SZ")

    assert result.bars == ()
    assert len(result.quarantined) == 2
    assert "invalid volume" in result.quarantined[0].reason
    assert "duplicate" in result.quarantined[1].reason
