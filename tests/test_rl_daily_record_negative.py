"""Negative invariants for the daily RL ledger contract."""
from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from src.position_manage.daily_record_validation import validate


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "rl_daily_record.sample.json"
SCHEMA = ROOT / "schemas" / "rl_daily_record.schema.json"


class DailyRecordNegativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base = json.loads(SAMPLE.read_text(encoding="utf-8"))
        cls.schema = json.loads(SCHEMA.read_text(encoding="utf-8"))

    def assert_invalid(self, mutate) -> None:
        record = copy.deepcopy(self.base)
        mutate(record)
        with self.assertRaises((ValueError, KeyError, TypeError, ZeroDivisionError)):
            validate(record, self.schema)

    def test_active_turnover_tampering_is_rejected(self) -> None:
        self.assert_invalid(
            lambda r: r["execution_risk_metrics"].__setitem__(
                "active_turnover", r["execution_risk_metrics"]["active_turnover"] + 0.01
            )
        )

    def test_carried_order_cannot_be_submitted_today(self) -> None:
        def mutate(record):
            order = record["orders"][0]
            order["submitted_qty_today"] = 0

        self.assert_invalid(mutate)

    def test_same_day_buy_cannot_create_sellable_shares(self) -> None:
        def mutate(record):
            record["actual_positions_after"]["600000.SH"]["sellable_quantity"] = 1

        self.assert_invalid(mutate)

    def test_reward_must_use_previous_close_reference(self) -> None:
        self.assert_invalid(lambda r: r.__setitem__("reward_nav_return", 0.0))

    def test_target_gap_cannot_exceed_remaining_order_quantity(self) -> None:
        def mutate(record):
            record["unfilled"][0]["target_gap_qty"] = record["unfilled"][0]["remaining_qty"] + 1

        self.assert_invalid(mutate)

    def test_low_level_saved_permutation_must_match_candidate_pool(self) -> None:
        self.assert_invalid(
            lambda r: r["low_action_prob"]["rollout_context"].__setitem__("permutation_symbols", [])
        )

    def test_low_level_remaining_exposure_must_reconcile_sequentially(self) -> None:
        self.assert_invalid(
            lambda r: r["low_action_prob"]["action_terms"][0].__setitem__("remaining_exposure_before", 0.5)
        )

    def test_policy_version_must_match_lineage(self) -> None:
        self.assert_invalid(
            lambda r: r["low_action_prob"].__setitem__("policy_version", "different-policy")
        )

    def test_terminal_option_duration_must_match_step_index(self) -> None:
        self.assert_invalid(
            lambda r: r["option_rollout"].__setitem__("actual_duration_trading_days", 2)
        )

    def test_advantage_maps_allow_negative_values_but_reject_unknown_symbols(self) -> None:
        record = copy.deepcopy(self.base)
        record["training_trace"]["high_counterfactual_advantage_by_symbol"]["000001.SZ"] = -0.00003
        record["training_trace"]["low_factor_advantage_by_symbol"]["600000.SH"] = -0.00011
        validate(record, self.schema)
        record["training_trace"]["low_factor_advantage_by_symbol"]["000002.SZ"] = 0.0001
        with self.assertRaises((ValueError, KeyError, TypeError, ZeroDivisionError)):
            validate(record, self.schema)


if __name__ == "__main__":
    unittest.main()
