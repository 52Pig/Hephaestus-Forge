import csv

from scripts.validation.audit_stage0_dataset import audit_bar_row_quality


def _write_bars(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["date", "open", "high", "low", "close", "volume", "amount", "adj_factor"],
        )
        writer.writeheader()
        writer.writerows(rows)


def test_bar_quality_audit_counts_duplicate_bad_values_and_zero_volume(tmp_path):
    data = tmp_path / "csv_data"
    data.mkdir()
    _write_bars(data / "000001.csv", [
        {"date": "2024-01-02", "open": "10", "high": "11", "low": "9", "close": "10.5",
         "volume": "100", "amount": "1050", "adj_factor": "1.0"},
        {"date": "2024-01-02", "open": "10", "high": "9", "low": "11", "close": "10",
         "volume": "-1", "amount": "0", "adj_factor": ""},
    ])

    result = audit_bar_row_quality(tmp_path)

    counts = result["counts"]
    assert counts["rows"] == 2
    assert counts["duplicate_symbol_date_rows"] == 1
    assert counts["invalid_ohlc_rows"] == 1
    assert counts["negative_volume_rows"] == 1
    assert counts["zero_amount_rows"] == 1
    assert counts["invalid_adj_factor_rows"] == 1
    assert counts["missing_adj_factor_rows"] == 1
    assert result["files_with_any_issue"] == 1


def test_bar_quality_audit_accepts_compact_yyyymmdd_dates(tmp_path):
    data = tmp_path / "csv_data"
    data.mkdir()
    _write_bars(data / "000002.csv", [
        {"date": "20240102", "open": "10", "high": "11", "low": "9", "close": "10.5",
         "volume": "100", "amount": "1050", "adj_factor": "1.0"},
    ])

    result = audit_bar_row_quality(tmp_path)

    assert result["counts"].get("invalid_date_rows", 0) == 0
    assert result["files_with_any_issue"] == 0


def test_bar_quality_audit_reports_missing_headers_and_does_not_pass_them(tmp_path):
    data = tmp_path / "csv_data"
    data.mkdir()
    (data / "bad.csv").write_text("date,close\n2024-01-02,10\n", encoding="utf-8")

    result = audit_bar_row_quality(tmp_path)

    assert result["counts"]["files_missing_required_headers"] == 1
    assert result["files_with_any_issue"] == 1
    assert result["note"] == "structural diagnostics only; not a Stage 0 signoff"
    assert len(result["source_files"][0]["sha256"]) == 64
    assert len(result["source_manifest_sha256"]) == 64
