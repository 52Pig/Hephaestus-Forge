import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_baostock_price_supplement import market_code


def test_market_code_maps_main_board_markets():
    assert market_code("000533") == "sz.000533"
    assert market_code("600519.0") == "sh.600519"
    assert market_code("900901") == "sh.900901"


def test_market_code_rejects_non_mainland_code():
    with pytest.raises(ValueError):
        market_code("801001")


def test_market_code_rejects_baostock_unsupported_beijing_code():
    for code in ("830000", "920270"):
        with pytest.raises(ValueError, match="does not support Beijing"):
            market_code(code)
