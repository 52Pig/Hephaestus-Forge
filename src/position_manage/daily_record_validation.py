"""Validate a hierarchical-RL daily record's cross-field ledger invariants.

Usage: python scripts/validation/validate_rl_daily_record.py [record.json]
The JSON Schema check runs as well when jsonschema is installed.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = ROOT / "docs" / "contracts" / "schemas" / "rl_daily_record.schema.json"
DEFAULT_RECORD = ROOT / "docs" / "contracts" / "examples" / "rl_daily_record.sample.json"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(a: float, b: float, *, tol: float = 1e-7) -> bool:
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def validate(record: dict, schema: dict) -> list[str]:
    checks: list[str] = []
    required = set(schema["required"])
    properties = set(schema["properties"])
    require(required <= record.keys(), f"missing required fields: {sorted(required - record.keys())}")
    require(record.keys() <= properties, f"unknown top-level fields: {sorted(record.keys() - properties)}")
    require(record["schema_version"] == "2.6.0", "unsupported schema_version")
    checks.append("required and top-level fields")

    def parse_time(value: str, label: str) -> datetime:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        require(parsed.tzinfo is not None, f"{label} must include a timezone")
        require(parsed.utcoffset() == timedelta(hours=8), f"{label} must use Asia/Shanghai (+08:00)")
        return parsed

    low_cutoff = parse_time(record["low_feature_cutoff_time"], "low_feature_cutoff_time")
    low_decision = parse_time(record["decision_time_low"], "decision_time_low")
    mark_time = parse_time(record["mark_time"], "mark_time")
    nav_before_time = parse_time(record["nav_before_time"], "nav_before_time")
    nav_reference_time = parse_time(record["nav_reference_time"], "nav_reference_time")
    require(low_cutoff <= low_decision, "low-level feature cutoff is after its decision")
    require(low_decision <= mark_time, "low-level decision is after end-of-day mark")
    require(nav_reference_time < nav_before_time <= low_decision,
            "NAV reference and pre-decision account snapshot timestamps are inconsistent")
    require(record["nav_reference_before"] > 0, "previous-session NAV reference must be positive")
    require(mark_time.date().isoformat() == record["trade_date"], "mark_time Asia/Shanghai date differs from trade_date")
    if record["decision_time_high"] is None:
        require(record["high_feature_cutoff_time"] is None and record["high_action"] is None
                and record["high_action_prob"] is None,
                "high-level action, probability, decision time, and cutoff must all be null on a carry day")
    else:
        require(record["high_action"] is not None and record["high_action_prob"] is not None,
                "new high-level decision requires action and probability")
        high_cutoff=parse_time(record["high_feature_cutoff_time"],"high_feature_cutoff_time")
        high_decision=parse_time(record["decision_time_high"],"decision_time_high")
        require(high_cutoff <= high_decision, "high-level feature cutoff is after its decision")
        require(high_decision <= low_decision, "high-level decision is after low-level decision")
    for order in record["orders"]:
        submitted_at=parse_time(order["submitted_at"],f"submitted_at:{order['order_id']}")
        reference_at=parse_time(order["notional_reference_time"],f"notional_reference_time:{order['order_id']}")
        if order["submitted_qty_today"] > 0:
            require(order["submitted_qty_today"] == order["qty"],
                    f"new order quantity must match original order quantity: {order['order_id']}")
            require(submitted_at.date().isoformat() == record["trade_date"],
                    f"new order submission is outside this trade_date: {order['order_id']}")
            require(submitted_at >= low_decision, f"new order submitted before low-level decision: {order['order_id']}")
            require(submitted_at <= mark_time, f"new order submitted after end-of-day mark: {order['order_id']}")
        else:
            require(submitted_at.date().isoformat() < record["trade_date"],
                    f"carried order must retain an earlier submission date: {order['order_id']}")
            require(submitted_at <= mark_time, f"carried order submitted after end-of-day mark: {order['order_id']}")
        require(reference_at <= low_cutoff, f"notional reference uses data after low-level feature cutoff: {order['order_id']}")
    for fill in record["fills"]:
        fill_at=parse_time(fill["fill_time"],f"fill_time:{fill['order_id']}")
        order=next(o for o in record["orders"] if o["order_id"]==fill["order_id"])
        submitted_at=parse_time(order["submitted_at"],f"submitted_at:{order['order_id']}")
        require(fill_at >= submitted_at, f"fill precedes order submission: {fill['order_id']}")
        require(fill_at.date().isoformat() == record["trade_date"], f"fill is outside this trade_date: {fill['order_id']}")
        require(fill_at <= mark_time, f"fill is after end-of-day mark: {fill['order_id']}")
    for event in record["account_events"]:
        event_at=parse_time(event["effective_at"],f"effective_at:{event['event_id']}")
        require(event_at.date().isoformat() == record["trade_date"], f"account event is outside this trade_date: {event['event_id']}")
        require(event_at <= mark_time, f"account event is after end-of-day mark: {event['event_id']}")
        if event["accounting_phase"] == "PRE_DECISION":
            require(event_at <= low_decision, f"PRE_DECISION event occurs after low-level decision: {event['event_id']}")
        else:
            require(event_at > low_decision, f"POST_DECISION event occurs at or before low-level decision: {event['event_id']}")
    checks.append("timezone-aware point-in-time decision, order, fill, and mark chronology")

    actions = record["high_action"]
    high_prob = record["high_action_prob"]
    eligible = set(record["eligible_pool"])
    lineage = record["data_lineage"]
    option = record["option_rollout"]
    require(record["low_action_prob"]["policy_version"] == lineage["low_policy_version"],
            "low-level probability policy version differs from data lineage")
    low_context = record["low_action_prob"]["rollout_context"]
    require(low_context["rollout_id"] == lineage["rollout_id"],
            "low-level rollout ID differs from data lineage")
    require(low_context["rng_seed"] == lineage["rollout_seed"],
            "low-level RNG seed differs from data lineage")
    require(low_context["rng_algorithm"] == lineage["rng_algorithm"],
            "low-level RNG algorithm differs from data lineage")
    require(option["start_trade_date"] <= record["trade_date"],
            "option starts after the record trade date")
    require(0.0 <= option["discount_factor"] <= 1.0,
            "option discount_factor must be in [0, 1]")
    require(1 <= option["step_index"] <= option["planned_duration_trading_days"],
            "option step index is outside its planned duration")
    if option["step_index"] == 1:
        require(option["start_trade_date"] == record["trade_date"],
                "first option step must start on the record trade date")
    else:
        require(option["start_trade_date"] < record["trade_date"],
                "continuing option must have started before the record trade date")
    if option["is_terminal"]:
        require(option["termination_reason"] != "INCOMPLETE",
                "terminal option cannot have INCOMPLETE termination reason")
        require(option["actual_duration_trading_days"] == option["step_index"],
                "terminal option actual duration must equal its terminal step index")
        require(option["discounted_reward_total"] is not None,
                "terminal option must store its discounted cumulative return")
        if option["termination_reason"] == "SCHEDULED_END":
            require(option["step_index"] == option["planned_duration_trading_days"],
                    "scheduled option termination must occur at planned duration")
    else:
        require(option["termination_reason"] == "INCOMPLETE",
                "nonterminal option must be explicitly marked INCOMPLETE")
        require(option["actual_duration_trading_days"] is None
                and option["discounted_reward_total"] is None,
                "nonterminal option cannot claim a completed duration or return")
    if actions is not None:
        require(option["step_index"] == 1 and option["start_trade_date"] == record["trade_date"],
                "a new high-level action must begin a new option on step one")
        require(option["origin_decision_id"] == record["decision_id"],
                "new option origin must equal the current decision_id")
    else:
        require(option["step_index"] > 1,
                "a carry day without a new high-level action must continue an existing option")
    if actions is None:
        require(high_prob is None, "high-level probability present without a new high-level action")
    else:
        require({symbol for symbol, action in actions.items() if action == "LONG"} == eligible,
                "eligible_pool does not match LONG high-level actions")
        exits = {symbol: 0.0 for symbol, action in actions.items() if action == "EXIT"}
        require(record["exit_target"] == exits, "exit_target must contain exactly EXIT symbols at zero")
        require(high_prob is not None, "high-level action is missing its sampling probability")
        require(high_prob["policy_version"] == lineage["high_policy_version"],
                "high-level probability policy version differs from data lineage")
        per_symbol = high_prob["per_symbol"]
        if high_prob["sampling_mode"] == "factorized_masked_categorical_v1":
            log_prob = 0.0
            for symbol, action in actions.items():
                require(symbol in per_symbol, f"missing high-level probability for {symbol}")
                term = per_symbol[symbol]
                require(term["selected_action"] == action, f"selected high action mismatch for {symbol}")
                valid = set(term["valid_actions"])
                probabilities = term["probabilities"]
                require(valid and close(sum(probabilities[a] for a in valid), 1.0),
                        f"valid action probabilities do not sum to one for {symbol}")
                require(all(close(probabilities[a], 0.0) for a in probabilities if a not in valid),
                        f"masked action has nonzero probability for {symbol}")
                selected = probabilities[action]
                require(selected > 0, f"selected high action has zero probability for {symbol}")
                log_prob += math.log(selected)
            require(close(high_prob["joint_log_prob"], log_prob),
                    "factorized high-level joint_log_prob does not equal selected-action log probabilities")
        else:
            trace = high_prob.get("sampling_trace")
            require(trace, "sequential slate probability requires a sampling trace")
            trace_log_prob = 0.0
            for term in trace:
                symbol = term["symbol"]
                require(symbol in actions and actions[symbol] == term["selected_action"],
                        f"sequential trace action mismatch for {symbol}")
                require(close(term["conditional_log_prob"], math.log(term["conditional_probability"])),
                        f"sequential trace log probability mismatch for {symbol}")
                trace_log_prob += term["conditional_log_prob"]
            require(close(high_prob["joint_log_prob"], trace_log_prob),
                    "sequential joint_log_prob does not equal trace log probabilities")
    checks.append("high-level action masks, pool, exits, and joint probability")

    metrics = record["execution_risk_metrics"]
    require(close(metrics["nav_before"], record["nav_before"]), "execution risk NAV differs from ledger NAV")
    submitted_buy = sum(o["submitted_qty_today"] * o["notional_reference_price"] for o in record["orders"] if o["side"] == "BUY")
    submitted_sell = sum(o["submitted_qty_today"] * o["notional_reference_price"] for o in record["orders"] if o["side"] == "SELL")
    active_buy = sum((o["qty"] - o["filled_qty_before"]) * o["notional_reference_price"]
                     for o in record["orders"] if o["side"] == "BUY")
    active_sell = sum((o["qty"] - o["filled_qty_before"]) * o["notional_reference_price"]
                      for o in record["orders"] if o["side"] == "SELL")
    filled_buy = sum(f["qty"] * f["price"] for f in record["fills"] if f["side"] == "BUY")
    filled_sell = sum(f["qty"] * f["price"] for f in record["fills"] if f["side"] == "SELL")
    require(close(metrics["submitted_buy_notional"], submitted_buy), "submitted BUY notional mismatch")
    require(close(metrics["submitted_sell_notional"], submitted_sell), "submitted SELL notional mismatch")
    require(close(metrics["active_buy_notional"], active_buy), "active BUY notional mismatch")
    require(close(metrics["active_sell_notional"], active_sell), "active SELL notional mismatch")
    require(close(metrics["filled_buy_notional"], filled_buy), "filled BUY notional mismatch")
    require(close(metrics["filled_sell_notional"], filled_sell), "filled SELL notional mismatch")
    submitted_turnover=(submitted_buy+submitted_sell)/record["nav_before"]
    active_turnover=(active_buy+active_sell)/record["nav_before"]
    filled_turnover=(filled_buy+filled_sell)/record["nav_before"]
    require(close(metrics["submitted_turnover"], submitted_turnover), "submitted turnover mismatch")
    require(close(metrics["active_turnover"], active_turnover), "active turnover mismatch")
    require(close(metrics["filled_turnover"], filled_turnover), "filled turnover mismatch")
    require(metrics["active_turnover"] <= record["projection_constraints"]["turnover_cap"] + 1e-9,
            "gross opening order-load ratio, including carried orders, exceeds the configured hard cap")
    submitted_by_symbol: dict[str, float] = {}
    active_by_symbol: dict[str, float] = {}
    for order in record["orders"]:
        active_qty = order["qty"] - order["filled_qty_before"]
        require(0 <= order["filled_qty_before"] <= order["qty"],
                f"invalid opening fill quantity for {order['order_id']}")
        submitted_today = order["submitted_qty_today"]
        require(submitted_today in (0, order["qty"]),
                f"submitted_qty_today must be zero or the full original order quantity: {order['order_id']}")
        if submitted_today:
            require(order["filled_qty_before"] == 0,
                    f"new order cannot have prior fills: {order['order_id']}")
        if active_qty:
            active_by_symbol[order["symbol"]] = active_by_symbol.get(order["symbol"], 0.0) + active_qty * order["notional_reference_price"]
    active_symbols = set(active_by_symbol)
    adv = metrics["trailing_adv_notional_by_symbol"]
    participation = metrics["adv_participation_by_symbol"]
    require(set(adv) == active_symbols == set(participation),
            "ADV denominator/participation symbols must match active-order symbols")
    for symbol, notional in active_by_symbol.items():
        require(close(participation[symbol], notional / adv[symbol]),
                f"ADV participation does not reconcile for {symbol}")
        require(participation[symbol] <= record["projection_constraints"]["max_adv_participation"] + 1e-9,
                f"ADV participation exceeds configured cap for {symbol}")
    checks.append("submitted/active-order-load/filled turnover and carried-order ADV participation")

    low = record["low_action_post_projection"]
    low_prob = record["low_action_prob"]
    constraints = record["projection_constraints"]
    weights = low["weights"]
    require(set(weights) <= eligible, "low-level weights contain symbols outside eligible_pool")
    require(close(sum(weights.values()) + low["cash_weight"], 1.0),
            "low-level weights plus cash do not sum to one")
    require(sum(weights.values()) <= constraints["max_total_exposure"] + 1e-9,
            "low-level weights exceed max_total_exposure")
    require(low["cash_weight"] + 1e-9 >= constraints["cash_buffer"],
            "low-level cash is below the configured buffer")
    require(all(w <= constraints["max_single_name_weight"] + 1e-9 for w in weights.values()),
            "low-level weight exceeds max_single_name_weight")
    industry_by_symbol = constraints["industry_by_symbol"]
    industry_caps = constraints["industry_caps"]
    require(eligible <= set(industry_by_symbol), "missing point-in-time industry label for eligible symbols")
    industry_weights: dict[str, float] = {}
    for symbol, weight in weights.items():
        industry = industry_by_symbol[symbol]
        require(industry in industry_caps, f"no configured industry cap for {industry}")
        industry_weights[industry] = industry_weights.get(industry, 0.0) + weight
    for industry, industry_weight in industry_weights.items():
        require(industry_weight <= industry_caps[industry] + 1e-9,
                f"low-level weights exceed industry cap for {industry}")
    require(bool(lineage["industry_classification_version"]),
            "industry classification version is required for point-in-time reproducibility")
    terms = low_prob["action_terms"]
    term_by_symbol = {term["symbol"]: term for term in terms}
    require(len(term_by_symbol) == len(terms), "duplicate low-level action term symbol")
    require(set(term_by_symbol) == eligible,
            "low-level action terms must account for every eligible symbol exactly once")
    permutation = low_context["permutation_symbols"]
    require(len(permutation) == len(set(permutation)) and set(permutation) == eligible,
            "low-level rollout permutation must contain every eligible symbol exactly once")
    sampled_log_prob = 0.0
    included_weights = {}
    remaining_exposure = constraints["max_total_exposure"]
    industry_remaining = dict(industry_caps)
    for sequence_index, symbol in enumerate(permutation):
        term = term_by_symbol[symbol]
        require(term["sequence_index"] == sequence_index,
                f"low-level sequence index disagrees with saved permutation for {symbol}")
        industry = industry_by_symbol[symbol]
        require(industry in industry_remaining, f"no configured industry cap for {industry}")
        expected_industry_remaining = industry_remaining[industry]
        expected_single_cap = constraints["max_single_name_weight"]
        expected_cap = min(remaining_exposure, expected_industry_remaining, expected_single_cap)
        require(close(term["remaining_exposure_before"], remaining_exposure),
                f"remaining exposure snapshot mismatch for {symbol}")
        require(close(term["industry_remaining_before"], expected_industry_remaining),
                f"industry remaining snapshot mismatch for {symbol}")
        require(close(term["single_name_cap"], expected_single_cap),
                f"single-name cap snapshot mismatch for {symbol}")
        require(close(term["cap"], expected_cap),
                f"sample cap does not equal the current hard-constraint minimum for {symbol}")
        p = term["gate_probability"]
        gate_log_prob = math.log(p if term["included"] else 1.0 - p) if (p > 0 if term["included"] else p < 1) else None
        require(gate_log_prob is not None and close(term["gate_log_prob"], gate_log_prob),
                f"low-level gate log probability mismatch for {symbol}")
        sampled_log_prob += gate_log_prob
        if term["included"]:
            cap = term["cap"]
            x = term["normalized_sample"]
            require(cap > 0 and close(term["sampled_weight"], cap * x),
                    f"sampled low-level weight does not match transformed sample for {symbol}")
            require(term["sampled_weight"] <= remaining_exposure + 1e-9
                    and term["sampled_weight"] <= expected_industry_remaining + 1e-9
                    and term["sampled_weight"] <= expected_single_cap + 1e-9,
                    f"sampled low-level weight exceeds a remaining hard cap for {symbol}")
            require(cap <= constraints["max_single_name_weight"] + 1e-9,
                    f"sample cap exceeds single-name limit for {symbol}")
            alpha, beta = term["alpha"], term["beta"]
            beta_log_norm = math.lgamma(alpha) + math.lgamma(beta) - math.lgamma(alpha + beta)
            expected_conditional_log_prob = ((alpha - 1) * math.log(x) + (beta - 1) * math.log1p(-x)
                                             - beta_log_norm - math.log(cap))
            require(close(term["conditional_weight_log_prob"], expected_conditional_log_prob),
                    f"low-level conditional log probability mismatch for {symbol}")
            sampled_log_prob += expected_conditional_log_prob
            included_weights[symbol] = term["sampled_weight"]
            remaining_exposure -= term["sampled_weight"]
            industry_remaining[industry] -= term["sampled_weight"]
        else:
            require(term["conditional_weight_log_prob"] is None,
                    f"excluded low-level action has conditional density for {symbol}")
            require(close(term["sampled_weight"], 0.0),
                    f"excluded low-level action must have zero weight for {symbol}")
            if expected_cap <= 1e-12:
                require(close(p, 0.0),
                        f"zero-cap symbol must have a masked zero inclusion probability for {symbol}")
    require(set(included_weights) == set(weights), "post-projection weights disagree with inclusion gates")
    require(all(close(included_weights[s], weights[s]) for s in weights),
            "post-projection weights disagree with sampled weights")
    require(close(low_prob["old_log_prob"], sampled_log_prob),
            "low-level old_log_prob does not match sampled action terms")
    training_trace = record["training_trace"]
    if training_trace is not None:
        high_advantages = training_trace["high_counterfactual_advantage_by_symbol"]
        low_advantages = training_trace["low_factor_advantage_by_symbol"]
        require(training_trace["high_action_origin_decision_id"] == option["origin_decision_id"],
                "high-level advantage origin differs from the option's originating decision")
        if high_advantages:
            require(option["is_terminal"],
                    "high-level counterfactual advantages are only attached when the option return is complete")
            if option["origin_decision_id"] == record["decision_id"]:
                require(set(high_advantages) == set(actions or {}),
                        "high counterfactual advantages must match originating high-level actions")
        else:
            require(not option["is_terminal"],
                    "terminal training trace must include originating high-level counterfactual advantages")
        require(set(low_advantages) == eligible,
                "low factor advantages must match the complete saved low-level action sequence")
        require(training_trace["high_option_discounted_return"] == option["discounted_reward_total"],
                "training trace option return differs from option rollout")
    checks.append("low-level action likelihood, projection, pool, and hard constraints")
    checks.append("2.6.0 rollout seed, permutation, stepwise caps, option horizon, and advantages")

    fills = record["fills"]
    order_list = record["orders"]
    orders = {o["order_id"]: o for o in order_list}
    require(len(orders) == len(order_list), "duplicate order_id in daily record")
    filled_today_by_order: dict[str, int] = {}
    post_events = [e for e in record["account_events"] if e["accounting_phase"] == "POST_DECISION"]
    cash_delta = 0.0
    for fill in fills:
        require(fill["order_id"] in orders, f"fill references unknown order {fill['order_id']}")
        order = orders[fill["order_id"]]
        require(fill["symbol"] == order["symbol"] and fill["side"] == order["side"],
                f"fill metadata disagrees with order {fill['order_id']}")
        require(fill["qty"] > 0 and fill["price"] > 0, "fill qty and price must be positive")
        require(close(fill["fee"], fill["commission"] + fill["stamp_tax"] + fill["transfer_fee"]),
                f"fee components do not sum for {fill['order_id']}")
        filled_today_by_order[fill["order_id"]] = filled_today_by_order.get(fill["order_id"], 0) + fill["qty"]
        notional = fill["qty"] * fill["price"]
        cash_delta += notional - fill["fee"] if fill["side"] == "SELL" else -notional - fill["fee"]
    unfilled_by_order = {}
    for remainder in record["unfilled"]:
        order_id = remainder["order_id"]
        require(order_id in orders, f"unfilled row references unknown order {order_id}")
        require(order_id not in unfilled_by_order, f"duplicate unfilled row for {order_id}")
        order = orders[order_id]
        require(remainder["symbol"] == order["symbol"] and remainder["side"] == order["side"],
                f"unfilled metadata disagrees with order {order_id}")
        unfilled_by_order[order_id] = remainder["remaining_qty"]
    for order_id, order in orders.items():
        before = order["filled_qty_before"]
        today = filled_today_by_order.get(order_id, 0)
        remainder = unfilled_by_order.get(order_id, 0)
        submitted_today = order["submitted_qty_today"]
        require(0 <= submitted_today <= order["qty"], f"invalid submitted_qty_today for {order_id}")
        require(0 <= before <= order["qty"], f"invalid filled_qty_before for {order_id}")
        require(before + today + remainder == order["qty"],
                f"order lifecycle quantities do not reconcile for {order_id}")
        if order["status"] == "FILLED":
            require(remainder == 0, f"FILLED order has a remainder: {order_id}")
        else:
            require(remainder > 0, f"non-FILLED order missing end-of-day remainder: {order_id}")
    other_asset_delta = 0.0
    other_liability_delta = 0.0
    for event in post_events:
        cash_delta += event["cash_delta"]
        other_asset_delta += event["other_asset_delta"]
        other_liability_delta += event["other_liability_delta"]
    require(close(record["actual_cash_after"], record["actual_cash_before"] + cash_delta),
            "cash ledger does not reconcile to fills and account events")
    require(close(record["other_assets_after"], record["other_assets_before"] + other_asset_delta),
            "non-cash asset ledger does not reconcile to account events")
    require(close(record["other_liabilities_after"], record["other_liabilities_before"] + other_liability_delta),
            "non-cash liability ledger does not reconcile to account events")
    require(close(record["actual_cash_before"], record["available_cash_before"] + record["frozen_cash_before"]),
            "opening cash != available + frozen cash")
    require(close(record["actual_cash_after"], record["available_cash_after"] + record["frozen_cash_after"]),
            "ending cash != available + frozen cash")
    sell_filled_by_symbol: dict[str, int] = {}
    for fill in fills:
        if fill["side"] == "SELL":
            sell_filled_by_symbol[fill["symbol"]] = sell_filled_by_symbol.get(fill["symbol"], 0) + fill["qty"]
    for symbol, sold_qty in sell_filled_by_symbol.items():
        before_position = record["actual_positions_before"].get(symbol)
        require(before_position is not None, f"sell fill has no opening position for {symbol}")
        require(sold_qty <= before_position["sellable_quantity"],
                f"sell fills exceed opening sellable quantity for {symbol}")
    for symbol, position in record["actual_positions_after"].items():
        require(0 <= position["sellable_quantity"] <= position["quantity"],
                f"invalid ending sellable quantity for {symbol}")
    expected_qty = {s: p["quantity"] for s, p in record["actual_positions_before"].items()}
    expected_sellable = {s: p["sellable_quantity"] for s, p in record["actual_positions_before"].items()}
    for fill in fills:
        direction = 1 if fill["side"] == "BUY" else -1
        expected_qty[fill["symbol"]] = expected_qty.get(fill["symbol"], 0) + direction * fill["qty"]
        if fill["side"] == "SELL":
            expected_sellable[fill["symbol"]] = expected_sellable.get(fill["symbol"], 0) - fill["qty"]
    for event in post_events:
        if event["symbol"] is not None:
            expected_qty[event["symbol"]] = expected_qty.get(event["symbol"], 0) + event["share_delta"]
            expected_sellable[event["symbol"]] = expected_sellable.get(event["symbol"], 0) + event["sellable_share_delta"]
        else:
            require(event["share_delta"] == 0 and event["sellable_share_delta"] == 0,
                    f"share change requires a security symbol: {event['event_id']}")
    actual_qty = {s: p["quantity"] for s, p in record["actual_positions_after"].items()}
    actual_sellable = {s: p["sellable_quantity"] for s, p in record["actual_positions_after"].items()}
    symbols = set(expected_qty) | set(actual_qty) | set(expected_sellable) | set(actual_sellable)
    require(all(expected_qty.get(s, 0) == actual_qty.get(s, 0) for s in symbols),
            "share ledger does not reconcile to fills and account events")
    require(all(expected_sellable.get(s, 0) == actual_sellable.get(s, 0) for s in symbols),
            "sellable-share ledger does not reconcile; same-day buys must remain T+1 blocked")

    # Every remaining difference from the explicit end target must have exactly
    # one recorded execution/defer/block explanation, with BUY positive, SELL negative.
    residual_reasons: dict[str, int] = {}
    for row in record["unfilled"]:
        sign = 1 if row["side"] == "BUY" else -1
        require(row["target_gap_qty"] <= row["remaining_qty"],
                f"target_gap_qty exceeds remaining order qty for {row['order_id']}")
        residual_reasons[row["symbol"]] = residual_reasons.get(row["symbol"], 0) + sign * row["target_gap_qty"]
    for category in ("deferred", "t1_blocked", "limit_blocked"):
        for row in record[category]:
            qty = row.get("remaining_qty", row.get("qty"))
            sign = 1 if row["side"] == "BUY" else -1
            residual_reasons[row["symbol"]] = residual_reasons.get(row["symbol"], 0) + sign * qty
    target = record["target_positions"]
    symbols = set(target) | set(actual_qty) | set(residual_reasons)
    for symbol in symbols:
        target_qty = target.get(symbol, 0)
        actual = actual_qty.get(symbol, 0)
        require(residual_reasons.get(symbol, 0) == target_qty - actual,
                f"unfilled/deferred/blocked quantities do not explain target gap for {symbol}")
    checks.append("target gaps reconciled to unfilled, deferred, and blocked quantities")
    checks.append("fill fees, order quantities, account events, cash and share ledger")

    opening_mv = sum(p["market_value"] for p in record["actual_positions_before"].values())
    require(close(record["nav_before"], record["actual_cash_before"] + opening_mv
                  + record["other_assets_before"] - record["other_liabilities_before"]),
            "opening NAV != cash + positions + non-cash assets - liabilities")
    for position in record["actual_positions_before"].values():
        require(close(position["market_value"], position["quantity"] * position["mark_price"]),
                "opening market value does not match quantity and mark price")
        require(parse_time(position["mark_price_as_of"], "opening position mark") <= nav_before_time,
                "opening position mark is later than opening snapshot")
        require(close(position["weight"], position["market_value"] / record["nav_before"]),
                "opening position weight does not reconcile to NAV")
    market_value = sum(p["market_value"] for p in record["actual_positions_after"].values())
    require(close(record["nav_after"], record["actual_cash_after"] + market_value
                  + record["other_assets_after"] - record["other_liabilities_after"]),
            "ending NAV != cash + positions + non-cash assets - liabilities")
    for position in record["actual_positions_after"].values():
        require(close(position["market_value"], position["quantity"] * position["mark_price"]),
                "ending market value does not match quantity and mark price")
        require(parse_time(position["mark_price_as_of"], "ending position mark") <= mark_time,
                "ending position mark is later than NAV mark")
        require(close(position["weight"], position["market_value"] / record["nav_after"]),
                "ending position weight does not reconcile to NAV")
    require(close(record["reward_nav_return"], record["nav_after"] / record["nav_reference_before"] - 1),
            "reward_nav_return does not reconcile")
    log_return = math.log(record["nav_after"] / record["nav_reference_before"])
    require(close(record["reward_log_return"], log_return), "reward_log_return does not reconcile")
    require(close(record["reward_cost_adjusted"], log_return), "cost-adjusted reward differs from net log return")
    require(close(record["reward_total"], record["reward_cost_adjusted"] + record["reward_penalty"]),
            "reward_total does not reconcile")
    checks.append("NAV, weights basis, and rewards")

    events = record["account_events"]
    event_ids = [e["event_id"] for e in events]
    require(len(event_ids) == len(set(event_ids)), "duplicate account event IDs")
    require(all(e["symbol"] is not None or (e["share_delta"] == 0 and e["sellable_share_delta"] == 0) for e in events),
            "share delta requires a security symbol")
    checks.append("account-event idempotency keys")

    try:
        import jsonschema  # type: ignore
    except ImportError:
        checks.append("JSON Schema library unavailable; structural/cross-field checks only")
    else:
        try:
            jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()).validate(record)
        except jsonschema.ValidationError as exc:
            raise ValueError(f"JSON Schema validation failed: {exc.message}") from exc
        checks.append("JSON Schema Draft 2020-12")
    return checks


def main() -> int:
    path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_RECORD
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    record = json.loads(path.read_text(encoding="utf-8"))
    try:
        checks = validate(record, schema)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"PASS: {path}")
    for check in checks:
        print(f"- {check}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
