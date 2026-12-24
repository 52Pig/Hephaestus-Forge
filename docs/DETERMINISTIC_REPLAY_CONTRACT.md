# Forge and Atropos deterministic replay contract

This contract defines the smallest replay that must pass before a historical
RL result can be compared across the two engines. It is an accounting audit,
not a performance test.

## Canonical fixture

- Initial cash: `100000.00 CNY`.
- Symbol: `600000.SH`; raw execution and mark prices are used throughout.
- Day 1: submit a 200-share buy. Only 100 shares fill at `10.00`.
- Day 1: a 100-share sell attempt is blocked by T+1.
- Day 2: the 100 remaining shares fill at `10.20`; the 100 shares bought on
  day 1 become sellable before orders are evaluated.
- Day 2: sell the day-1 lot at `10.30`.
- A buy and a sell use the same fee schedule: commission `0.025%`, minimum
  commission `5.00`, transfer fee `0.001%`, and sell stamp tax `0.05%`.

The fixture must record every order, fill, blocked quantity, fee component,
cash, position quantities, and close NAV after each decision. Fill IDs and
client order IDs are stable so a replay can be safely run twice.

## Required alignment

The replay configuration must explicitly select one execution mode in both
engines:

1. `immediate_raw`: fill at the supplied raw price with no implicit slippage;
2. `next_bar_open`: submit after the signal cutoff and fill at the next bar's
   raw open, with the same slippage model and participation cap.

An engine must reject a replay when the mode, fee schedule, lot size, price
mode, or participation rule is absent. Adjusted prices or composite adjusted
volume cannot be used for cash, NAV, ADV, or participation.

## Pass criteria

The normalized JSONL comparison must have no missing decisions, orders, or
fills. Cash and NAV may differ by at most `0.01 CNY`; prices by at most
`1e-6 CNY`. Every difference outside these tolerances is a blocking defect and
must identify the first divergent event.

The first focused Forge/Atropos fixture now exercises this path through the
Atropos broker and portfolio, the Forge ledger and order-fee accumulator, then
serializes each side's normalized daily records to JSONL and compares them.
It covers partial buys, a same-day T+1 sell rejection, next-session settlement,
a partial fill at a second raw price, a sale of only the prior-session lot,
minimum commission, sell stamp tax, transfer fees, cash, positions, and close
NAV. This establishes parity for this small deterministic fixture only. The
Forge target-weight adapter does not yet emit the full execution trace directly,
and this test does not prove parity for price limits, suspensions, intraday
participation, corporate actions, realistic market impact, or production data.

The replay is required for each later change to fees, T+1, corporate actions,
price-limit handling, or fill timing. Passing it does not authorize live
trading or establish profitability.
