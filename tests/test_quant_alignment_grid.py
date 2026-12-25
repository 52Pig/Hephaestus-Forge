import json

from scripts.validation.audit_stage0_dataset import audit_quant_alignment_grid


def _record(code, volume, amount):
    return {code: {
        "code": code,
        "d": [["20240506093100", 10, 11, 9, 10, volume, amount]],
        "i": {}, "name": code,
    }}


def test_alignment_grid_is_fixed_and_reports_missing_without_inference(tmp_path):
    source = tmp_path / "source_data" / "quant_data" / "2024"
    current = tmp_path / "quant_data"
    csv_dir = tmp_path / "csv_data"
    source.mkdir(parents=True)
    current.mkdir()
    csv_dir.mkdir()
    (source / "hs_quant_base_20240506.json").write_text(
        json.dumps(_record("000001.SZ", 100, 1000)), encoding="utf-8")
    (current / "hs_quant_base_20240506.json").write_text(
        json.dumps(_record("000001.SZ", 1, 1000)), encoding="utf-8")
    (csv_dir / "000001.csv").write_text(
        "date,open,high,low,close,volume,amount\n"
        "2024-05-06,10,11,9,10,1,1000\n", encoding="utf-8")

    result = audit_quant_alignment_grid(
        tmp_path, trade_dates=("20240506",), symbols=("000001", "000002"),
    )

    assert result["requested_sample_count"] == 2
    assert result["matched_sample_count"] == 1
    assert result["missing_sample_count"] == 1
    assert result["missing_grid_cell_count"] == 1
    assert result["samples"][0]["source_to_current_volume_ratio"] == 100
    assert result["samples"][0]["current_to_daily_volume_ratio"] == 1
    assert result["note"].endswith("not a full-market quality signoff")
