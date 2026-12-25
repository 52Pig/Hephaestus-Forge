import json

from scripts.validation.audit_pit_metadata_snapshots import audit_tree


def test_audit_tree_reports_quarantine_reasons_and_manifest(tmp_path):
    directory = tmp_path / "a_share_metadata" / "2020"
    directory.mkdir(parents=True)
    valid = {
        "asof_date": "2020-01-02", "source_update_date": "2019-12-30",
        "code": "600000", "name": "浦发银行", "industry": "J66",
        "source": "fixture",
    }
    missing_industry = dict(valid, code="600001", name="ST示例", industry="")
    (directory / "metadata_20200102.jsonl").write_text(
        json.dumps(valid, ensure_ascii=False) + "\n" +
        json.dumps(missing_industry, ensure_ascii=False) + "\n", encoding="utf-8")

    result = audit_tree(tmp_path)

    assert result["file_count"] == 1
    assert result["snapshot_date_count"] == 1
    assert result["accepted_rows"] == 1
    assert result["quarantined_rows"] == 1
    assert result["files_with_quarantine"] == 1
    assert result["quarantine_reasons"] == {"industry is missing": 1}
    assert len(result["source_manifest_sha256"]) == 64
