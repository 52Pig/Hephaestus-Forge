import json

from scripts.audit_local_status_candidates import audit_candidates


def test_candidate_inventory_distinguishes_empty_and_aggregate_files(tmp_path):
    (tmp_path / "kpl_data" / "20260511").mkdir(parents=True)
    (tmp_path / "logs").mkdir()
    (tmp_path / "kpl_data" / "20260511" / "limit_up_list.json").write_text("{}", encoding="utf-8")
    (tmp_path / "logs" / "v1_daily_limit_strength_data_20260511.json").write_text(
        json.dumps({"all_limit_up_num": 10, "continue_limit_up_list": [2, 3]}), encoding="utf-8"
    )

    report = audit_candidates(tmp_path)

    assert report["status"] == "DIAGNOSTIC_ONLY"
    assert report["candidate_groups"]["kpl_limit_up_list"]["all_parseable_json_empty_objects"]
    assert report["candidate_groups"]["daily_limit_strength_logs"]["symbol_level_rows_found"] == 0
    assert report["summary"]["valid_pit_status_source_confirmed"] is False


def test_candidate_inventory_reports_parse_errors(tmp_path):
    (tmp_path / "kpl_data" / "20260511").mkdir(parents=True)
    (tmp_path / "kpl_data" / "20260511" / "limit_up_list.json").write_text("{", encoding="utf-8")

    report = audit_candidates(tmp_path)

    assert report["candidate_groups"]["kpl_limit_up_list"]["files"][0]["parse_status"] == "FAIL"
    assert report["summary"]["parse_failures"] == 1


def test_candidate_inventory_detects_per_security_rows_without_approving_source(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "v1_daily_limit_strength_data_20260511.json").write_text(
        json.dumps([{"symbol": "600000.SH", "is_limit_up": True}]), encoding="utf-8"
    )

    report = audit_candidates(tmp_path)

    assert report["summary"]["symbol_level_records_detected"] == 1
    assert report["summary"]["valid_pit_status_source_confirmed"] is False
