import json

import pytest

from data.common.pit_metadata import (
    load_pit_metadata_jsonl,
    normalize_symbol,
    parse_st_name,
    write_metadata_report,
)


def _row(**updates):
    row = {
        "asof_date": "2020-01-02",
        "source_update_date": "2019-12-30",
        "code": "600000",
        "name": "浦发银行",
        "industry": "J66货币金融服务",
        "source": "fixture",
    }
    row.update(updates)
    return row


def test_metadata_loader_normalizes_exchange_and_st_rule(tmp_path):
    path = tmp_path / "metadata.jsonl"
    path.write_text(json.dumps(_row(name="*ST示例"), ensure_ascii=False) + "\n", encoding="utf-8")

    result = load_pit_metadata_jsonl(path, as_of_date="2020-01-02")

    assert result.status == "PASS"
    assert result.rows[0].symbol == "600000.SH"
    assert result.rows[0].is_st is True
    assert result.rows[0].st_rule_version == "prefix_st_v1"
    assert result.rows[0].source_update_date == "2019-12-30"


@pytest.mark.parametrize("updates,reason", [
    ({"industry": ""}, "industry is missing"),
    ({"source_update_date": "2020-01-03"}, "after requested date"),
    ({"asof_date": "2020-01-03"}, "differs from requested"),
])
def test_metadata_loader_quarantines_pit_violations(tmp_path, updates, reason):
    path = tmp_path / "metadata.jsonl"
    path.write_text(json.dumps(_row(**updates), ensure_ascii=False) + "\n", encoding="utf-8")

    result = load_pit_metadata_jsonl(path, as_of_date="2020-01-02")

    assert result.status == "QUARANTINED"
    assert result.rows == ()
    assert reason in result.quarantined[0].reason
    with pytest.raises(ValueError, match="quarantined"):
        result.require_complete()


def test_metadata_loader_rejects_duplicate_and_malformed_rows(tmp_path):
    path = tmp_path / "metadata.jsonl"
    path.write_text(
        json.dumps(_row(), ensure_ascii=False) + "\n"
        + json.dumps(_row(), ensure_ascii=False) + "\n"
        + "not-json\n",
        encoding="utf-8",
    )

    result = load_pit_metadata_jsonl(path, as_of_date="2020-01-02")

    assert len(result.rows) == 1
    assert len(result.quarantined) == 2
    assert "duplicate" in result.quarantined[0].reason
    assert "Expecting value" in result.quarantined[1].reason


def test_symbol_mapping_and_st_rule_are_explicit():
    assert normalize_symbol("000001") == "000001.SZ"
    assert normalize_symbol("688001") == "688001.SH"
    assert normalize_symbol("830001") == "830001.BJ"
    assert normalize_symbol("000001.SZ") == "000001.SZ"
    assert parse_st_name("SST示例")
    assert not parse_st_name("普通公司")
    with pytest.raises(ValueError):
        normalize_symbol("999999")
    with pytest.raises(ValueError):
        parse_st_name("ST示例", rule_version="unknown")


def test_metadata_report_is_atomic_and_cannot_overwrite_source(tmp_path):
    path = tmp_path / "metadata.jsonl"
    report = tmp_path / "audit" / "metadata.json"
    path.write_text(json.dumps(_row(), ensure_ascii=False) + "\n", encoding="utf-8")
    result = load_pit_metadata_jsonl(path, as_of_date="2020-01-02")

    write_metadata_report(result, report)
    assert json.loads(report.read_text(encoding="utf-8"))["status"] == "PASS"
    assert not report.with_suffix(report.suffix + ".tmp").exists()
    with pytest.raises(ValueError, match="must not overwrite"):
        write_metadata_report(result, path)
