"""Build a fail-closed Stage 1A report from validated daily records.

The manifest is intentionally explicit: it names the frozen data/execution
evidence, OOS strategies, and capacity-attribution sidecars.  It never chooses
or tunes a strategy from OOS results.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import yaml
import jsonschema

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.position_manage.evaluation.baseline_metrics import (check_stage1a_gates, paired_moving_block_bootstrap,
                                         summarize_daily_records)
from src.position_manage.daily_record_validation import SCHEMA_PATH, validate


REQUIRED_SCENARIOS = {"base", "cost_stress", "capacity_stress", "combined_severe"}
SCENARIO_EXPECTATIONS = {
    "base": {"adv_cap": .02, "commission_multiplier": 1.0, "tax_multiplier": 1.0, "slippage_multiplier": 1.0},
    "cost_stress": {"adv_cap": .02, "commission_multiplier": 1.5, "tax_multiplier": 1.0, "slippage_multiplier": 1.5},
    "capacity_stress": {"adv_cap": .01, "commission_multiplier": 1.0, "tax_multiplier": 1.0, "slippage_multiplier": 1.0},
    "combined_severe": {"adv_cap": .01, "commission_multiplier": 1.0, "tax_multiplier": 1.0, "slippage_multiplier": 2.0},
}
REQUIRED_EVIDENCE = {
    "stage0_status": "PASS", "forge_atropos_replay_status": "PASS",
    "unseen_oos_attestation": True, "protocol_frozen": True,
}
RISK_SCENARIO_KEY = {"base": "base", "cost_stress": "cost_stress",
                     "capacity_stress": "capacity_stress",
                     "combined_severe": "combined_severe_stress"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                validate(row, schema)
            except Exception as exc:
                raise ValueError(f"{path}:{line_no}: invalid daily record: {exc}") from exc
            rows.append(row)
    decision_ids = [str(row["decision_id"]) for row in rows]
    trade_dates = [str(row["trade_date"]) for row in rows]
    if len(decision_ids) != len(set(decision_ids)):
        raise ValueError(f"{path}: duplicate decision_id")
    if trade_dates != sorted(trade_dates) or len(trade_dates) != len(set(trade_dates)):
        raise ValueError(f"{path}: records must contain one row per date in chronological order")
    return rows


def fill_key(fill: dict[str, Any]) -> str:
    identity = {key: fill[key] for key in ("order_id", "symbol", "side", "qty", "price", "fill_time")}
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def read_capacity(path: Path, records_by_id: dict[str, dict[str, Any]],
                  fill_lookup: dict[str, dict[str, Any]],
                  order_lookup: dict[str, dict[str, Any]]) -> dict[str, Any]:
    result = {}
    seen_fills: set[str] = set()
    schema = json.loads((ROOT / "schemas" / "stage1a_capacity_attribution.schema.json").read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker())
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                validator.validate(row)
                gap_id = str(row["target_gap_id"])
                origin_id = str(row["origin_decision_id"])
                origin_date = str(row["origin_trade_date"])
                symbol = str(row["symbol"])
                side = str(row["side"])
                eligible_shares = int(row["eligible_target_gap_shares"])
                reference_price = float(row["origin_reference_price_raw"])
                eligible = float(row["eligible_target_gap_notional"])
                matched = float(row["matched_filled_notional"])
                fills = row["matched_fills"]
                if not isinstance(fills, list):
                    raise ValueError("matched_fills must be an array")
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid capacity attribution row") from exc
            if (not gap_id or not origin_id
                    or not re.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", symbol) or side not in ("BUY", "SELL")
                    or eligible_shares <= 0 or not math.isfinite(reference_price) or reference_price <= 0
                    or not math.isfinite(eligible) or not math.isfinite(matched)):
                raise ValueError(f"{path}:{line_no}: invalid capacity attribution values")
            if eligible < 0 or matched < 0 or matched > eligible + .01 or not math.isclose(
                    eligible, eligible_shares * reference_price, rel_tol=0, abs_tol=.02):
                raise ValueError(f"{path}:{line_no}: inconsistent capacity attribution amounts")
            signed_shares = eligible_shares if side == "BUY" else -eligible_shares
            expected_gap_id = f"{origin_id}|{symbol}|{side}|{signed_shares}"
            if gap_id != expected_gap_id:
                raise ValueError(f"{path}:{line_no}: target_gap_id does not match the frozen origin mapping")
            matched_from_fills = 0.0
            matched_shares = 0
            for fill in fills:
                fill_id = str(fill["fill_key"])
                order_id = str(fill["order_id"])
                quantity = int(fill["quantity"])
                ledger_fill = fill_lookup.get(fill_id)
                order = order_lookup.get(order_id)
                if (not fill_id or not order_id or quantity <= 0 or fill_id in seen_fills
                        or ledger_fill is None or ledger_fill["order_id"] != order_id
                        or ledger_fill["symbol"] != symbol or ledger_fill["side"] != side
                        or int(ledger_fill["qty"]) != quantity or order is None
                        or order["symbol"] != symbol or order["side"] != side
                        or order["submitted_at"][:10] < origin_date
                        or ledger_fill["trade_date"] < origin_date):
                    raise ValueError(f"{path}:{line_no}: invalid or multiply-attributed fill")
                seen_fills.add(fill_id)
                matched_shares += quantity
                matched_from_fills += quantity * reference_price
            if matched_shares > eligible_shares or not math.isclose(matched_from_fills, matched,
                                                                    rel_tol=0, abs_tol=.02):
                raise ValueError(f"{path}:{line_no}: matched fills do not reconcile to originating gap")
            if gap_id in result:
                raise ValueError(f"{path}:{line_no}: duplicate target_gap_id in capacity attribution")
            if origin_id not in records_by_id or records_by_id[origin_id]["trade_date"] != origin_date:
                raise ValueError(f"{path}:{line_no}: target gap origin is outside/mismatched with the OOS records")
            origin_record = records_by_id[origin_id]
            target_qty = int(origin_record["target_positions"].get(symbol, 0))
            held_qty = int(origin_record["actual_positions_before"].get(symbol, {}).get("quantity", 0))
            signed_gap = target_qty - held_qty
            if ((side == "BUY" and signed_gap <= 0) or (side == "SELL" and signed_gap >= 0)
                    or eligible_shares > abs(signed_gap)):
                raise ValueError(f"{path}:{line_no}: attributed target gap exceeds or reverses the recorded target")
            result[gap_id] = {"origin_decision_id": origin_id, "origin_trade_date": origin_date,
                              "symbol": symbol, "side": side,
                              "eligible_target_gap_shares": eligible_shares,
                              "origin_reference_price_raw": reference_price,
                              "eligible_target_gap_notional": eligible,
                              "matched_filled_notional": matched,
                              "matched_fills": [{"fill_key": str(fill["fill_key"]),
                                                 "trade_date": fill_lookup[str(fill["fill_key"])]["trade_date"],
                                                 "quantity": int(fill["quantity"])} for fill in fills]}
    eligible_total = sum(item["eligible_target_gap_notional"] for item in result.values())
    matched_total = sum(item["matched_filled_notional"] for item in result.values())
    return {"eligible_target_gap_notional": eligible_total,
            "matched_filled_notional": matched_total,
            "fill_ratio": matched_total / eligible_total if eligible_total > 0 else None,
            "target_gap_count": len(result), "target_gaps": list(result.values())}


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def _check_hash_file(base: Path, manifest: dict[str, Any], file_key: str, hash_key: str,
                     incomplete: list[str]) -> bytes | None:
    if not manifest.get(file_key) or not manifest.get(hash_key):
        incomplete.append(f"missing manifest.{file_key} or {hash_key}")
        return None
    path = _resolve(base, manifest[file_key])
    try:
        payload = path.read_bytes()
    except OSError as exc:
        incomplete.append(f"cannot read {file_key}: {exc}")
        return None
    actual = "sha256:" + hashlib.sha256(payload).hexdigest()
    if actual != manifest[hash_key]:
        incomplete.append(f"{hash_key} does not match {file_key}")
    return payload


def _candidate_gate(candidate: dict[str, Any], baseline: dict[str, Any],
                    scenario: str, limits: dict[str, Any],
                    bootstrap: dict[str, Any] | None) -> dict[str, Any]:
    base_checks = check_stage1a_gates(candidate, max_drawdown=limits["max_drawdown"],
                                      max_volatility=limits["max_volatility"],
                                      min_sharpe=limits["min_sharpe"],
                                      min_fill_ratio=limits["min_fill_ratio"], min_cagr=0.0,
                                      max_active_turnover=limits["max_active_turnover"],
                                      max_gross_exposure=limits["max_gross_exposure"],
                                      max_adv_participation=limits["max_adv_participation"],
                                      max_single_name_weight=limits["max_single_name_weight"],
                                      max_industry_weight=limits["max_industry_weight"])
    relative = candidate["net_cagr"] - baseline["net_cagr"]
    checks = dict(base_checks["checks"])
    checks["relative_cagr_vs_top50"] = (
        relative > 0 if limits.get("require_strictly_positive_relative_cagr", False)
        else relative >= limits["min_relative_cagr"])
    checks["base_paired_bootstrap_lower_gt_zero"] = (
        bootstrap is not None and bootstrap["ci_95_lower"] > 0) if scenario == "base" else True
    if base_checks["status"] == "INCOMPLETE":
        status = "INCOMPLETE"
    else:
        status = "PASS" if all(checks.values()) else "FAIL"
    return {"status": status, "checks": checks, "relative_cagr_vs_top50": relative,
            "paired_bootstrap": bootstrap}


def _capacity_for_dates(capacity: dict[str, Any], start_date: str, end_date: str) -> dict[str, float] | None:
    gaps = [gap for gap in capacity["target_gaps"] if start_date <= gap["origin_trade_date"] <= end_date]
    if not gaps:
        return None
    eligible = sum(gap["eligible_target_gap_notional"] for gap in gaps)
    # Count only fills that occurred inside this exact evaluation window.
    matched = sum(fill["quantity"] * gap["origin_reference_price_raw"]
                  for gap in gaps for fill in gap["matched_fills"]
                  if start_date <= fill["trade_date"] <= end_date)
    return {"eligible_target_gap_notional": eligible, "matched_filled_notional": matched}


def _risk_limits(risk_config: dict[str, Any] | None, scenario: str) -> dict[str, Any]:
    expected_scenario = SCENARIO_EXPECTATIONS[scenario]
    policy = (risk_config or {}).get("evaluation", {}).get("stress_gate_policy", {})
    configured = policy.get(RISK_SCENARIO_KEY[scenario], {})
    learned = (risk_config or {}).get("evaluation", {}).get("learned_model_acceptance", {})
    return {
        "max_drawdown": float(configured.get("max_drawdown", 0)),
        "max_volatility": float(configured.get("max_annualized_volatility", 0)),
        "min_sharpe": float(configured.get("min_sharpe", 0)),
        "min_fill_ratio": float(configured.get("min_fill_ratio", 0)),
        "min_relative_cagr": float(configured.get("min_cagr_gain_vs_primary_baseline", 0)),
        "require_strictly_positive_relative_cagr": bool(
            configured.get("require_strictly_positive_relative_cagr_vs_primary_baseline", False)),
        "max_drawdown_underperformance_vs_selected_rule": float(
            learned.get("max_base_drawdown_underperformance_vs_selected_rule", 0) if scenario == "base"
            else learned.get("max_stress_drawdown_underperformance_vs_selected_rule", 0)),
        "max_active_turnover": float((risk_config or {}).get("limits", {}).get("max_active_turnover", 0)),
        "max_gross_exposure": float((risk_config or {}).get("limits", {}).get("max_gross_exposure", 0)),
        "max_adv_participation": expected_scenario["adv_cap"],
        "max_single_name_weight": float((risk_config or {}).get("limits", {}).get("max_single_name_weight", 0)),
        "max_industry_weight": float((risk_config or {}).get("limits", {}).get("max_industry_weight", 0)),
    }


def _window_checks(metrics: dict[str, Any], rule_metrics: dict[str, Any], limits: dict[str, Any], *,
                   require_positive_cagr: bool, min_fill_ratio: float | None = None,
                   require_relative_drawdown: bool = True) -> dict[str, bool]:
    checks = {
        "max_drawdown": metrics["max_drawdown"] <= limits["max_drawdown"],
        "annualized_volatility": metrics["annualized_volatility"] <= limits["max_volatility"],
        "active_turnover": metrics["peak_active_turnover"] <= limits["max_active_turnover"],
        "gross_exposure": metrics["peak_gross_exposure"] <= limits["max_gross_exposure"],
        "adv_participation": metrics["peak_adv_participation"] <= limits["max_adv_participation"],
        "single_name_weight": metrics["peak_single_name_weight"] <= limits["max_single_name_weight"],
        "industry_weight": (metrics["industry_weights_complete"]
                            and metrics["peak_industry_weight"] <= limits["max_industry_weight"]),
    }
    if require_relative_drawdown:
        checks["relative_drawdown_vs_selected_rule"] = metrics["max_drawdown"] <= (
            rule_metrics["max_drawdown"] + limits["max_drawdown_underperformance_vs_selected_rule"])
    if require_positive_cagr:
        checks["positive_net_cagr"] = metrics["net_cagr"] > 0
    if min_fill_ratio is not None:
        checks["target_gap_fill_ratio"] = (metrics["fill_ratio"] is not None
                                           and metrics["fill_ratio"] >= min_fill_ratio)
    return checks


def build_report(manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    evidence = manifest.get("evidence", {})
    incomplete = []
    try:
        import jsonschema
        manifest_schema = json.loads((ROOT / "schemas" / "stage1a_report_manifest.schema.json").read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(manifest_schema, format_checker=jsonschema.FormatChecker()).validate(manifest)
    except ImportError:
        incomplete.append("jsonschema package unavailable; manifest structure was not validated")
    except Exception as exc:
        incomplete.append(f"manifest JSON Schema validation failed: {getattr(exc, 'message', str(exc))}")
    for field, expected in REQUIRED_EVIDENCE.items():
        if evidence.get(field) != expected:
            incomplete.append(f"evidence.{field} must be {expected!r}")
    for field in ("protocol_id", "risk_budget_version", "risk_budget_sha256", "risk_budget_config",
                  "feature_manifest_file", "feature_manifest_sha256", "data_snapshot_file", "data_snapshot_sha256",
                  "universe_file", "universe_sha256", "calendar_file", "calendar_sha256", "forge_commit",
                  "atropos_commit", "execution_model_version", "fee_model_version", "slippage_model_version",
                  "primary_baseline_id", "candidate_strategy_id", "validation_selected_rule_id",
                  "validation_selection_frozen_at"):
        if not manifest.get(field):
            incomplete.append(f"missing manifest.{field}")
    risk_config = None
    if manifest.get("risk_budget_config"):
        raw_config = _check_hash_file(base_dir, manifest, "risk_budget_config", "risk_budget_sha256", incomplete)
        if raw_config is not None:
            try:
                risk_config = yaml.safe_load(raw_config)
                if risk_config.get("risk_budget_version") != manifest.get("risk_budget_version"):
                    incomplete.append("risk-budget version mismatch")
            except (yaml.YAMLError, AttributeError) as exc:
                incomplete.append(f"risk-budget config is invalid: {exc}")
    _check_hash_file(base_dir, manifest, "feature_manifest_file", "feature_manifest_sha256", incomplete)
    _check_hash_file(base_dir, manifest, "data_snapshot_file", "data_snapshot_sha256", incomplete)
    _check_hash_file(base_dir, manifest, "universe_file", "universe_sha256", incomplete)
    calendar_payload = _check_hash_file(base_dir, manifest, "calendar_file", "calendar_sha256", incomplete)
    expected_dates = []
    if calendar_payload is not None:
        try:
            expected_dates = [line.strip() for line in calendar_payload.decode("utf-8").splitlines()
                              if line.strip()]
            for item in expected_dates:
                if __import__("datetime").date.fromisoformat(item).isoformat() != item:
                    raise ValueError("noncanonical date")
            if not expected_dates or len(expected_dates) != len(set(expected_dates)):
                raise ValueError("calendar must contain unique scoring dates")
        except (UnicodeError, ValueError) as exc:
            incomplete.append(f"OOS calendar is invalid: {exc}")
            expected_dates = []
    for evidence_file_key, expected_status in (("stage0_report", "PASS"),
                                                ("forge_atropos_replay_report", "PASS")):
        item = evidence.get(evidence_file_key)
        if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
            incomplete.append(f"evidence.{evidence_file_key} needs path and sha256")
            continue
        try:
            content = _resolve(base_dir, item["path"]).read_bytes()
            actual_hash = "sha256:" + hashlib.sha256(content).hexdigest()
            if actual_hash != item["sha256"]:
                incomplete.append(f"evidence.{evidence_file_key} hash mismatch")
            report_payload = json.loads(content.decode("utf-8"))
            if report_payload.get("status") != expected_status:
                incomplete.append(f"evidence.{evidence_file_key} does not state PASS")
            bindings = ({"data_snapshot_sha256": manifest.get("data_snapshot_sha256"),
                         "universe_sha256": manifest.get("universe_sha256"),
                         "calendar_sha256": manifest.get("calendar_sha256")}
                        if evidence_file_key == "stage0_report" else
                        {"forge_commit": manifest.get("forge_commit"),
                         "atropos_commit": manifest.get("atropos_commit"),
                         "execution_model_version": manifest.get("execution_model_version"),
                         "fee_model_version": manifest.get("fee_model_version")})
            for name, expected in bindings.items():
                if report_payload.get(name) != expected:
                    incomplete.append(f"evidence.{evidence_file_key} {name} does not match frozen manifest")
            if evidence_file_key == "stage0_report" and not all(
                    report_payload.get(name) for name in ("approval_id", "reviewer", "approved_at")):
                incomplete.append("Stage 0 PASS report lacks an approval reference")
        except (OSError, UnicodeError, json.JSONDecodeError, AttributeError) as exc:
            incomplete.append(f"evidence.{evidence_file_key} unavailable or invalid: {exc}")
    attestation = evidence.get("unseen_oos_attestation_file")
    if not isinstance(attestation, dict) or not attestation.get("path") or not attestation.get("sha256"):
        incomplete.append("evidence.unseen_oos_attestation_file needs path and sha256")
    else:
        try:
            content = _resolve(base_dir, attestation["path"]).read_bytes()
            actual_hash = "sha256:" + hashlib.sha256(content).hexdigest()
            if actual_hash != attestation["sha256"]:
                incomplete.append("unseen OOS attestation hash mismatch")
            attested = json.loads(content.decode("utf-8"))
            if attested.get("unseen_oos_attested") is not True or attested.get("protocol_frozen_before_oos_access") is not True:
                incomplete.append("unseen OOS attestation is absent or not frozen before access")
            if attested.get("protocol_id") != manifest.get("protocol_id"):
                incomplete.append("unseen OOS attestation protocol_id mismatch")
            if attested.get("calendar_sha256") != manifest.get("calendar_sha256"):
                incomplete.append("unseen OOS attestation calendar hash mismatch")
            try:
                attested_at = datetime.fromisoformat(str(attested["attested_at"]).replace("Z", "+00:00"))
                if attested_at.tzinfo is None:
                    raise ValueError("attested_at must be timezone aware")
                if expected_dates:
                    first_oos = datetime.fromisoformat(expected_dates[0] + "T00:00:00+08:00")
                    if attested_at >= first_oos:
                        incomplete.append("unseen OOS attestation was not recorded before OOS scoring began")
                frozen_at = datetime.fromisoformat(str(manifest["validation_selection_frozen_at"]).replace("Z", "+00:00"))
                if frozen_at.tzinfo is None or (expected_dates and frozen_at >= first_oos):
                    incomplete.append("validation-selected baseline was not frozen before OOS scoring")
            except (KeyError, TypeError, ValueError) as exc:
                incomplete.append(f"OOS attestation/freeze time is invalid: {exc}")
        except (OSError, UnicodeError, json.JSONDecodeError, AttributeError) as exc:
            incomplete.append(f"unseen OOS attestation unavailable or invalid: {exc}")
    selection_bytes = _check_hash_file(base_dir, manifest, "validation_selection_file",
                                       "validation_selection_sha256", incomplete)
    if selection_bytes is not None:
        try:
            selection = json.loads(selection_bytes.decode("utf-8"))
            selection_schema = json.loads((ROOT / "schemas" / "stage1a_validation_selection.schema.json").read_text(encoding="utf-8"))
            jsonschema.Draft202012Validator(selection_schema,
                format_checker=jsonschema.FormatChecker()).validate(selection)
            if selection.get("selected_rule_id") != manifest.get("validation_selected_rule_id"):
                incomplete.append("validation selection artifact does not match selected rule ID")
            if selection.get("frozen_at") != manifest.get("validation_selection_frozen_at"):
                incomplete.append("validation selection artifact timestamp mismatch")
            if selection.get("candidate_id_excluded") != manifest.get("candidate_strategy_id"):
                incomplete.append("candidate under test was not excluded from validation baseline selection")
            if manifest.get("validation_selected_rule_id") not in selection.get("eligible_rule_ids", []):
                incomplete.append("validation-selected rule was not an eligible validation baseline")
            if expected_dates:
                first_oos_day = date.fromisoformat(expected_dates[0])
                if date.fromisoformat(selection["validation_period_end"]) >= first_oos_day:
                    incomplete.append("validation period overlaps or follows OOS scoring")
                frozen_time = datetime.fromisoformat(selection["frozen_at"].replace("Z", "+00:00"))
                if frozen_time.tzinfo is None or frozen_time.date() >= first_oos_day:
                    incomplete.append("validation baseline selection was not frozen before OOS")
        except Exception as exc:
            incomplete.append(f"validation selection artifact is invalid: {getattr(exc, 'message', str(exc))}")
    scenarios = manifest.get("scenarios", {})
    if set(scenarios) != REQUIRED_SCENARIOS:
        incomplete.append("manifest must contain exactly the four preregistered scenarios")
    baseline_id = manifest.get("primary_baseline_id")
    candidate_id = manifest.get("candidate_strategy_id")
    selected_rule_id = manifest.get("validation_selected_rule_id")
    if len({baseline_id, candidate_id, selected_rule_id}) != 3:
        incomplete.append("primary baseline, candidate, and validation-selected rule IDs must be distinct")
    if manifest.get("candidate_class") != "existing_signal_rule_allocation":
        incomplete.append("pre-PPO candidate must be an existing signal with rule-based allocation")
    scenario_results = {}
    all_gates_pass = True
    for scenario in sorted(REQUIRED_SCENARIOS & set(scenarios)):
        spec = scenarios[scenario]
        expected_scenario = SCENARIO_EXPECTATIONS[scenario]
        if any(not math.isclose(float(spec.get(key, -1)), expected, abs_tol=1e-12)
               for key, expected in expected_scenario.items()):
            incomplete.append(f"{scenario} execution stress parameters do not match the preregistered protocol")
        audit = spec.get("execution_audit", {})
        audit_payload = {}
        try:
            audit_bytes = _resolve(base_dir, audit["path"]).read_bytes()
            audit_hash = "sha256:" + hashlib.sha256(audit_bytes).hexdigest()
            if audit_hash != audit.get("sha256"):
                incomplete.append(f"{scenario} execution audit hash mismatch")
            audit_payload = json.loads(audit_bytes.decode("utf-8"))
            audit_schema = json.loads((ROOT / "schemas" / "stage1a_execution_audit.schema.json").read_text(encoding="utf-8"))
            jsonschema.Draft202012Validator(audit_schema,
                format_checker=jsonschema.FormatChecker()).validate(audit_payload)
            if (audit_payload.get("status") != "PASS" or audit_payload.get("scenario") != scenario
                    or audit_payload.get("adv_cap") != expected_scenario["adv_cap"]
                    or audit_payload.get("commission_multiplier") != expected_scenario["commission_multiplier"]
                    or audit_payload.get("tax_multiplier") != expected_scenario["tax_multiplier"]
                    or audit_payload.get("slippage_multiplier") != expected_scenario["slippage_multiplier"]
                    or audit_payload.get("data_snapshot_sha256") != manifest.get("data_snapshot_sha256")
                    or audit_payload.get("calendar_sha256") != manifest.get("calendar_sha256")
                    or audit_payload.get("forge_commit") != manifest.get("forge_commit")
                    or audit_payload.get("atropos_commit") != manifest.get("atropos_commit")
                    or audit_payload.get("unexplained_differences") != 0):
                incomplete.append(f"{scenario} execution audit does not bind PASS to the frozen scenario and data")
        except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
            incomplete.append(f"{scenario} execution audit unavailable or invalid: {exc}")
        strategies = spec.get("strategies", {})
        pair_results = {}
        if baseline_id not in strategies or candidate_id not in strategies or selected_rule_id not in strategies:
            incomplete.append(f"{scenario} lacks primary baseline, candidate, or frozen validation-selected-rule records")
            scenario_results[scenario] = {"status": "INCOMPLETE", "strategies": pair_results}
            all_gates_pass = False
            continue
        loaded = {}
        for strategy_id in sorted({baseline_id, candidate_id, selected_rule_id}):
            entry = strategies[strategy_id]
            record_path = _resolve(base_dir, entry["records"])
            capacity_path = _resolve(base_dir, entry["capacity_attribution"])
            records = read_jsonl(record_path)
            decisions = {str(row["decision_id"]): row for row in records}
            if records:
                first = records[0]
                initial_fields = {
                    "actual_cash_before": 100_000.0,
                    "available_cash_before": 100_000.0,
                    "frozen_cash_before": 0.0,
                    "nav_reference_before": 100_000.0,
                }
                for field, expected in initial_fields.items():
                    if not math.isclose(float(first[field]), expected, rel_tol=0, abs_tol=.01):
                        incomplete.append(f"{scenario}/{strategy_id}: first OOS account does not initialize at CNY 100,000")
                if first["actual_positions_before"] or first["other_assets_before"] or first["other_liabilities_before"]:
                    incomplete.append(f"{scenario}/{strategy_id}: first OOS account is not an empty cash account")
            fill_lookup = {}
            order_lookup = {}
            ambiguous = False
            for record in records:
                if record.get("execution_model_version") != entry.get("execution_model_version"):
                    incomplete.append(f"{scenario}/{strategy_id}: execution model version mismatch")
                if record.get("execution_model_version") != manifest.get("execution_model_version"):
                    incomplete.append(f"{scenario}/{strategy_id}: record execution model differs from frozen manifest")
                if record.get("data_lineage", {}).get("risk_budget_version") != manifest.get("risk_budget_version"):
                    incomplete.append(f"{scenario}/{strategy_id}: record risk-budget version differs from frozen manifest")
                if record.get("data_lineage", {}).get("fee_schedule_version") != entry.get("fee_schedule_version"):
                    incomplete.append(f"{scenario}/{strategy_id}: fee schedule version mismatch")
                if entry.get("fee_schedule_version") != manifest.get("fee_model_version"):
                    incomplete.append(f"{scenario}/{strategy_id}: fee schedule differs from frozen manifest")
                if not math.isclose(float(record["projection_constraints"]["max_adv_participation"]),
                                    expected_scenario["adv_cap"], abs_tol=1e-12):
                    incomplete.append(f"{scenario}/{strategy_id}: per-record ADV cap differs from scenario")
                for order in record["orders"]:
                    order_lookup.setdefault(order["order_id"], order)
                for fill in record["fills"]:
                    key = fill_key(fill)
                    if key in fill_lookup:
                        ambiguous = True
                    fill_lookup[key] = {**fill, "trade_date": record["trade_date"]}
            if ambiguous:
                incomplete.append(f"{scenario}/{strategy_id}: fills need stable unique identifiers; canonical fill key collides")
            capacity_total = read_capacity(capacity_path, decisions, fill_lookup, order_lookup)
            if capacity_total["target_gap_count"] == 0:
                incomplete.append(f"{scenario}/{strategy_id}: capacity attribution contains no target gaps")
            loaded[strategy_id] = (records, summarize_daily_records(records,
                                                                      capacity_attribution=capacity_total),
                                   capacity_total)
        baseline_records, baseline_metrics, baseline_capacity = loaded[baseline_id]
        candidate_records, candidate_metrics, candidate_capacity = loaded[candidate_id]
        selected_records, selected_metrics, selected_capacity = loaded[selected_rule_id]
        baseline_dates = [row["trade_date"] for row in baseline_records]
        candidate_dates = [row["trade_date"] for row in candidate_records]
        selected_dates = [row["trade_date"] for row in selected_records]
        if baseline_dates != candidate_dates or baseline_dates != selected_dates:
            incomplete.append(f"{scenario}: baseline, candidate and frozen selected-rule dates are not aligned")
        if len(baseline_dates) < 63:
            incomplete.append(f"{scenario}: fewer than 63 unique OOS sessions")
        if expected_dates and baseline_dates != expected_dates:
            incomplete.append(f"{scenario}: records do not exactly cover the frozen OOS calendar")
        expected_replay_records = sum(len(loaded[key][0]) for key in (baseline_id, candidate_id, selected_rule_id))
        if audit_payload.get("comparison_record_count", 0) < expected_replay_records:
            incomplete.append(f"{scenario}: Forge/Atropos replay audit omits one or more daily strategy records")
        bootstrap = None
        if scenario == "base" and len(baseline_dates) >= 20 and baseline_dates == candidate_dates == selected_dates:
            evaluation = (risk_config or {}).get("evaluation", {})
            bootstrap = paired_moving_block_bootstrap(
                candidate_metrics["daily_simple_returns"], baseline_metrics["daily_simple_returns"],
                block_length=int(evaluation.get("paired_block_bootstrap_block_length_trading_days", 20)),
                resamples=int(evaluation.get("paired_block_bootstrap_resamples", 10_000)),
                seed=int(evaluation.get("paired_block_bootstrap_seed", 20261025)))
        risk_policy = (risk_config or {}).get("evaluation", {}).get("stress_gate_policy", {})
        risk_key = RISK_SCENARIO_KEY[scenario]
        configured = risk_policy.get(risk_key, {})
        if not configured:
            incomplete.append(f"risk-budget config has no {risk_key} gate policy")
        limits = _risk_limits(risk_config, scenario)
        gate = _candidate_gate(candidate_metrics, baseline_metrics, scenario, limits, bootstrap)
        gate["not_below_validation_selected_rule_cagr"] = (
            candidate_metrics["net_cagr"] >= selected_metrics["net_cagr"])
        gate["drawdown_gap_vs_validation_selected_rule"] = (
            candidate_metrics["max_drawdown"] <= selected_metrics["max_drawdown"]
            + limits["max_drawdown_underperformance_vs_selected_rule"])
        if gate["status"] == "PASS" and not (gate["not_below_validation_selected_rule_cagr"]
                                               and gate["drawdown_gap_vs_validation_selected_rule"]):
            gate["status"] = "FAIL"

        # Non-overlapping 63-session score blocks retain the continuous-account
        # state in the source records; metrics use each block's opening NAV ref.
        block_reports = []
        block_passes = True
        for offset in range(0, len(candidate_records), 63):
            c_block = candidate_records[offset:offset + 63]
            b_block = baseline_records[offset:offset + 63]
            r_block = selected_records[offset:offset + 63]
            if len(c_block) != 63:
                incomplete.append(f"{scenario}: final OOS scoring block is shorter than 63 sessions")
                block_passes = False
                continue
            start_day, end_day = c_block[0]["trade_date"], c_block[-1]["trade_date"]
            cm = summarize_daily_records(c_block, capacity_attribution=_capacity_for_dates(
                candidate_capacity, start_day, end_day))
            bm = summarize_daily_records(b_block, capacity_attribution=_capacity_for_dates(
                baseline_capacity, start_day, end_day))
            rm = summarize_daily_records(r_block, capacity_attribution=_capacity_for_dates(
                selected_capacity, start_day, end_day))
            checks = _window_checks(cm, rm, limits, require_positive_cagr=False,
                                    require_relative_drawdown=False)
            passed = all(checks.values())
            block_passes &= passed
            block_reports.append({"start_trade_date": start_day, "end_trade_date": end_day,
                                  "candidate_metrics": cm, "top50_net_cagr": bm["net_cagr"],
                                  "selected_rule_metrics": rm, "status": "PASS" if passed else "FAIL",
                                  "checks": checks})

        # Overlapping 252-session stability windows step every 63 sessions.
        rolling_reports = []
        rolling_passes = []
        for offset in range(0, max(0, len(candidate_records) - 251), 63):
            c_window = candidate_records[offset:offset + 252]
            if len(c_window) < 252:
                continue
            b_window = baseline_records[offset:offset + 252]
            r_window = selected_records[offset:offset + 252]
            start_day, end_day = c_window[0]["trade_date"], c_window[-1]["trade_date"]
            cm = summarize_daily_records(c_window, capacity_attribution=_capacity_for_dates(
                candidate_capacity, start_day, end_day))
            bm = summarize_daily_records(b_window, capacity_attribution=_capacity_for_dates(
                baseline_capacity, start_day, end_day))
            rm = summarize_daily_records(r_window, capacity_attribution=_capacity_for_dates(
                selected_capacity, start_day, end_day))
            checks = _window_checks(cm, rm, limits, require_positive_cagr=True,
                                    min_fill_ratio=limits["min_fill_ratio"])
            checks["relative_cagr_vs_top50_positive"] = cm["net_cagr"] > bm["net_cagr"]
            passed = all(checks.values())
            rolling_passes.append(passed)
            rolling_reports.append({"start_trade_date": start_day, "end_trade_date": end_day,
                                    "candidate_metrics": cm, "top50_net_cagr": bm["net_cagr"],
                                    "selected_rule_metrics": rm, "status": "PASS" if passed else "FAIL",
                                    "checks": checks})
        evaluation_config = (risk_config or {}).get("evaluation", {})
        required_minimum = int(evaluation_config.get("minimum_passing_rolling_windows", 4))
        required_fraction = float(evaluation_config.get("rolling_window_required_pass_fraction", .80))
        min_rolling = max(required_minimum, math.ceil(required_fraction * len(rolling_reports)))
        if len(rolling_reports) < 4:
            incomplete.append(f"{scenario}: fewer than four complete 252-session rolling windows")
        rolling_summary_pass = len(rolling_reports) >= 4 and sum(rolling_passes) >= min_rolling
        rolling_hard_pass = all(
            report["candidate_metrics"]["max_drawdown"] <= limits["max_drawdown"]
            and report["candidate_metrics"]["annualized_volatility"] <= limits["max_volatility"]
            and report["candidate_metrics"]["peak_active_turnover"] <= limits["max_active_turnover"]
            and report["candidate_metrics"]["peak_gross_exposure"] <= limits["max_gross_exposure"]
            and report["candidate_metrics"]["peak_adv_participation"] <= limits["max_adv_participation"]
            and report["candidate_metrics"]["peak_single_name_weight"] <= limits["max_single_name_weight"]
            and report["candidate_metrics"]["industry_weights_complete"]
            and report["candidate_metrics"]["peak_industry_weight"] <= limits["max_industry_weight"]
            for report in rolling_reports)
        rolling_gate = {"status": "PASS" if rolling_summary_pass and rolling_hard_pass else
                        "INCOMPLETE" if len(rolling_reports) < 4 else "FAIL",
                        "passing_windows": sum(rolling_passes), "required_passing_windows": min_rolling,
                        "window_count": len(rolling_reports), "all_windows_hard_limits_pass": rolling_hard_pass}
        if gate["status"] == "PASS" and (not block_passes or rolling_gate["status"] != "PASS"):
            gate["status"] = "INCOMPLETE" if rolling_gate["status"] == "INCOMPLETE" else "FAIL"
        if gate["status"] != "PASS":
            all_gates_pass = False
        pair_results[baseline_id] = baseline_metrics
        pair_results[candidate_id] = candidate_metrics
        pair_results[selected_rule_id] = selected_metrics
        pair_results[candidate_id]["capacity_target_gap_count"] = candidate_capacity["target_gap_count"]
        scenario_results[scenario] = {"status": gate["status"], "candidate_gate": gate,
                                      "strategies": pair_results,
                                      "unique_date_count": len(set(baseline_dates)),
                                      "scored_63_session_blocks": block_reports,
                                      "all_63_session_blocks_pass": block_passes,
                                      "rolling_252_session_windows": rolling_reports,
                                      "rolling_window_gate": rolling_gate}
    final_status = "INCOMPLETE" if incomplete else "PASS" if all_gates_pass else "FAIL"
    return {"report_version": "stage1a/1.0.0", "protocol_id": manifest.get("protocol_id"),
            "status": final_status, "incomplete_reasons": incomplete,
            "evidence": evidence, "scenario_results": scenario_results,
            "interpretation": "Research feasibility gate only; PASS is not a live-trading authorization."}


def incomplete_report(manifest_path: Path, reason: str) -> dict[str, Any]:
    """Collect all absent inputs after a fail-closed build error."""
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return {"report_version": "stage1a/1.0.0", "status": "INCOMPLETE",
                "incomplete_reasons": [reason], "scenario_results": {}}
    missing = []
    path_keys = {"path", "records", "capacity_attribution", "risk_budget_config",
                 "feature_manifest_file", "data_snapshot_file", "universe_file", "calendar_file",
                 "validation_selection_file"}

    def walk(value: Any, parent: str = "") -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key in path_keys and isinstance(item, str):
                    candidate = _resolve(manifest_path.parent, item)
                    if "REPLACE" in item or not candidate.is_file():
                        missing.append(f"missing {parent + key}: {item}")
                else:
                    walk(item, parent + key + ".")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{parent}{index}.")

    walk(manifest)
    reasons = [reason, *sorted(set(missing))]
    scenarios = manifest.get("scenarios", {})
    scenario_results = {name: {"status": "INCOMPLETE"} for name in REQUIRED_SCENARIOS
                        if isinstance(scenarios, dict) and name in scenarios}
    return {"report_version": "stage1a/1.0.0", "protocol_id": manifest.get("protocol_id"),
            "status": "INCOMPLETE", "incomplete_reasons": reasons,
            "scenario_results": scenario_results,
            "interpretation": "Inputs are incomplete; no performance conclusion or PPO progression is available."}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path, help="Frozen JSON manifest with daily JSONL inputs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = build_report(args.manifest.resolve())
    except Exception as exc:
        report = incomplete_report(args.manifest.resolve(), str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
