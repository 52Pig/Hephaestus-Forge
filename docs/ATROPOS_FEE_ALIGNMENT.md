# Atropos fee alignment for partial fills

## Decision

The hierarchical-RL ledger charges minimum commission once per submitted order ID. Each fill books only the incremental commission needed to bring the order's cumulative commission up to `max(cumulative_filled_notional * commission_rate, min_commission)`. The final sum across fills must equal the commission on total filled notional. Unfilled quantity is never charged. Stamp duty and transfer fees remain per-fill notional costs.

A replacement submitted with a new order ID starts a new minimum-commission calculation. A retry or replay of the same logical order must retain the stable client/order identity and must not charge twice.

## Implemented Atropos behavior and remaining verification

- `execution/cost.py::AShareCostModel.calculate(side, price, quantity)` remains a stateless fill-level API and applies `max(fill_notional * rate, minimum)` on each call. It is still used by fill models to estimate a fill before broker lifecycle correction.
- `execution/broker.py::_max_fill_quantity` caps an attempt by participation and lot size. `_simulate_fill` passes a capped copy of the order into the fill model, so the returned fill quantity can be smaller than the remaining order.
- `execution/fill.py` has three fill paths (next-bar open, VWAP proxy, next-bar close); each calculates cost for the attempted fill quantity.
- `execution/broker.py::process_pending_orders` now replaces the simulated commission with the incremental order-level amount using cumulative filled notional and `order.commission` before cash validation and booking. Accepted fills update the order accumulator exactly once.
- Pending BUY cash reservation subtracts commission already assessed from the expected final order commission; the unfilled remainder is not charged a second minimum.
- Regression coverage exists for partial fills sharing one minimum. The stateless cost API still returns a per-call minimum, so callers outside the broker lifecycle must not treat it as the authoritative order commission.

The broker lifecycle owns authoritative order-level commission because the cost-model API has no order identity or prior commission state. Remaining Stage 1 work is deterministic parity replay against Forge at every fill, validation across all fill models, and recorded confirmation of actual broker rates and rounding.

## Required implementation behavior

For each accepted fill, use the order's cumulative filled notional before and after the attempt and its commission already assessed:

```text
new_cumulative_commission = max(cumulative_filled_notional_after * commission_rate,
                                min_commission)
incremental_fill_commission = new_cumulative_commission - commission_assessed_before
```

For a first fill, `commission_assessed_before` is zero. For no fill, do not assess any fee. Keep the calculation in the broker/order lifecycle (or an order-aware fee accumulator), where order ID and prior assessments are available. The `Fill` emitted to the ledger must contain this incremental amount before the fill-time cash check and portfolio booking. Update the order's accumulated commission exactly once after acceptance. On restart/replay, fill IDs and order IDs must make the fee update idempotent.

Cash reservation for a partially filled pending BUY must reserve remaining notional plus only the commission still expected on the final cumulative filled notional. It must not reserve a second minimum for the remainder. The check for a new, unfilled order still reserves at least one minimum commission. Canceled remainder carries no fee. Taxes/transfer charges are based only on filled notional.

## Acceptance tests

1. One fill below the minimum: total commission equals the configured minimum.
2. Two fills, each individually below the minimum, whose combined notional remains below the minimum threshold: the first fill assesses the minimum and the second assesses zero; order commission remains one minimum.
3. Partial fills cross the rate/minimum threshold: e.g. at 0.025% and CNY 5 minimum, fill CNY 10,000 then CNY 20,000; commissions are CNY 5 then CNY 2.50, total CNY 7.50.
4. A canceled order with a filled portion pays commission only on filled notional; the unfilled remainder does not affect commission.
5. A new replacement order ID incurs a fresh minimum; replaying the same fill ID does not change cash or commission twice.
6. Open/VWAP/close fill models all emit the same correct order-level commission for equivalent fills.
7. Pending BUY cash reservation accounts for the already assessed commission and does not reserve a duplicate minimum.
8. Sample accounting: each fill's `fee` equals commission + stamp tax + transfer fee; summed fill commission equals the order-level formula; Atropos and Forge cash/NAV match after every fill and at close.

The unit-level order accumulation behavior is implemented and regression-tested. Stage 1 remains blocked until a deterministic partial-fill replay matches the Forge ledger at every fill, all three fill models pass equivalent-fill tests, and actual broker rates/rounding are recorded in execution lineage.
