from trading_rules import price_limits


def test_main_board_limits():
    result = price_limits("600000.SH", 10.0)
    assert result.known
    assert result.limit_up == 11.0
    assert result.limit_down == 9.0


def test_st_and_growth_board_limits():
    assert price_limits("000001.SZ", 10.0, is_st=True).limit_up == 10.5
    assert price_limits("300001.SZ", 10.0).limit_up == 12.0
    assert price_limits("688001.SH", 10.0).limit_down == 8.0


def test_unknown_new_listing_is_not_guessed():
    result = price_limits("301001.SZ", 10.0, is_new_listing=True)
    assert not result.known
    assert result.limit_up is None
