import pytest

from data.common.market_data_contract import (
    MarketDataContractError, normalize_raw_bar, split_adjusted_volume,
)


def test_raw_bar_ignores_composite_adjustment_factor():
    bar = normalize_raw_bar(
        {"open": 10, "high": 11, "low": 9, "close": 10.5,
         "volume": 1000, "amount": 10500, "adj_factor": 3.2},
        symbol="000001.sz", trade_date="2024-01-02", source="csv_data",
    )
    assert bar.volume_shares == 1000
    assert bar.amount_cny == 10500


def test_unaudited_volume_unit_is_rejected():
    with pytest.raises(MarketDataContractError):
        normalize_raw_bar(
            {"open": 1, "high": 1, "low": 1, "close": 1,
             "volume": 10, "amount": 10},
            symbol="A", trade_date="2024-01-02", source="legacy", volume_unit="lots",
        )


def test_split_adjustment_requires_split_only_factor():
    with pytest.raises(MarketDataContractError):
        split_adjusted_volume(100, split_price_multiplier=None)
    assert split_adjusted_volume(100, split_price_multiplier=2) == 50


def test_raw_bar_rejects_inconsistent_ohlc_and_invalid_date():
    row = {"open": 10, "high": 9, "low": 8, "close": 8.5,
           "volume": 100, "amount": 900}
    with pytest.raises(MarketDataContractError, match="OHLC"):
        normalize_raw_bar(row, symbol="000001.SZ", trade_date="2024-01-02", source="fixture")

    row["high"] = 10
    with pytest.raises(MarketDataContractError, match="trade_date"):
        normalize_raw_bar(row, symbol="000001.SZ", trade_date="20240230", source="fixture")


def test_raw_bar_accepts_compact_trade_date():
    bar = normalize_raw_bar(
        {"open": 10, "high": 11, "low": 9, "close": 10.5,
         "volume": 1000, "amount": 10500},
        symbol="000001.SZ", trade_date="20240102", source="csv_data",
    )
    assert bar.trade_date == "20240102"
