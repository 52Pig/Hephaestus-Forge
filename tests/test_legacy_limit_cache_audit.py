import pickle

import numpy as np

from scripts.audit_legacy_limit_cache import audit_cache


def _write_cache(path, index, arrays):
    path.mkdir()
    with (path / "index.pkl").open("wb") as handle:
        pickle.dump(index, handle)
    for symbol, array in arrays.items():
        np.save(path / f"{symbol}_limit.npy", np.asarray(array, dtype=np.bool_))


def test_inventory_reports_legacy_cache_as_diagnostic_not_status(tmp_path):
    cache = tmp_path / "cache"
    _write_cache(cache, [
        {"stock": "000001.SZ", "date_idx": 2, "date": "20260427", "is_limit": True},
        {"stock": "600000.SH", "date_idx": 2, "date": "20260427", "is_limit": False},
    ], {
        "000001.SZ": [False, False, True],
        "600000.SH": [False, False, False],
    })

    report = audit_cache(cache)

    assert report["status"] == "DIAGNOSTIC_ONLY"
    assert report["index_rows"] == 2
    assert report["index_unique_dates"] == ["20260427"]
    assert report["limit_array_shapes"] == {"(3,)": 2}
    assert report["limit_array_true_entries"] == 1
    assert report["index_array_flag_mismatches"] == 0
    assert report["stage0_eligibility"] == "NOT_ELIGIBLE_AS_PIT_TRADING_STATUS"


def test_inventory_errors_when_array_does_not_match_index(tmp_path):
    cache = tmp_path / "cache"
    _write_cache(cache, [
        {"stock": "000001.SZ", "date_idx": 3, "date": "20260427", "is_limit": True},
        {"stock": "600000.SH", "date_idx": 0, "date": "20260427", "is_limit": False},
    ], {
        "000001.SZ": [False],
    })

    report = audit_cache(cache)

    assert report["status"] == "INVENTORY_ERRORS"
    assert report["missing_array_symbols"] == 1
    assert report["index_array_flag_mismatches"] == 1
