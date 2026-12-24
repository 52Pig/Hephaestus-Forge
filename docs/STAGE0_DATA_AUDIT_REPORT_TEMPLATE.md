# Stage 0 data and execution audit report template

This report must be completed and signed before any RL training or final date split is frozen. Empty or `UNKNOWN` values are failures, not pending experiment settings.

## Dataset identity

| Field | Required value | Result |
|---|---|---|
| Dataset root | `D:\tool\dataset` | |
| Source subdirectories and field ownership | `source_data\quant_data`, root `quant_data`, `csv_data`, `a_share_metadata`, `feature_data`, and other used directories listed separately | |
| PIT universe snapshot format/version | | |
| Historical coverage start/end | | |
| Trading-calendar version | | |
| Security-code mapping version | | |
| Feature manifest hash | | |
| Normalizer fit window and hash | | |
| Risk budget version and SHA-256 | | |
| Execution-price dataset/version | | |
| Corporate-action dataset/version | | |
| ADV snapshot dataset/version | | |
| Snapshot filename count / nonempty / parse-valid count by source tree | | |
| Minute interval and auction treatment by source tree | | |
| Raw amount/volume unit and vendor-adjustment audit | | |
| Fixed-date daily-vs-minute reconciliation sample and discrepancy IDs | | |
| Split-only volume-factor source/version or explicit disabled status | | |

## Required coverage checks

For a reproducible random sample of historical dates and securities, record pass counts and failing IDs for:

- point-in-time universe membership, including delisted securities and historical index changes;
- raw execution OHLCV, adjusted feature prices, volume, suspension state, price-limit state, ST status, and executable timestamps;
- each minute source's timestamp convention, 09:30 auction inclusion, total daily volume/amount reconciliation, unit conversion, and missing-file versus zero-trade classification;
- lot-size and odd-lot sell rules by security and date;
- dividends, bonus shares, splits, rights issues, delisting settlements, and withholding tax;
- trailing ADV values available at the decision cutoff without future bars;
- feature source cutoff, missing-value masks, scaler fit range, and feature ordering;
- identical date/code joins across Forge, Atropos, and the report artifacts.

Any missing field that prevents rebuilding the state, order decision, execution result, or NAV is a hard failure. Do not replace it with the current universe or a forward-filled execution assumption.

## Frozen time protocol

Record the exact train, validation, rolling OOS, and final holdout date ranges after the coverage audit. Every previously viewed output/date range must be listed; in this workspace the V20 2017–2025 summaries and results have already been viewed and cannot be relabeled as untouched final holdout. If no complete, point-in-time, previously unseen test period exists, leave `final_test_periods` empty and mark confirmation testing unavailable. Record the decision cutoff, earliest order submission, execution window, mark-to-market timestamp, and timezone. Verify sampled records satisfy:

```text
on high-level update: high_feature_cutoff <= decision_time_high <= decision_time_low
on carry day:       prior option origin record is joined by origin_decision_id
low_feature_cutoff <= decision_time_low < order_submit_time
  <= earliest_fill_time <= mark_time
```

On a carry day, the current high-level action, probability, decision time, and feature cutoff are null by contract; verify the stored option origin against its original decision record instead of requiring a current `decision_time_high`.

A same-day close signal and same-close fill is prohibited unless the data explicitly contains a tradable pre-close decision timestamp and matching execution window.

## Execution reconciliation gate

Attach the deterministic Forge/Atropos replay ID and compare, for every fill and account event, order ID, client ID, symbol, side, quantity, price, fees, cash, settled shares, available shares, frozen cash, and close NAV. Differences must be classified as price, fee, rounding, lot/T+1, tradability, account-event, or timestamp differences. Any unexplained difference fails Stage 0/1.

## Sign-off

- Data owner:
- Execution owner:
- Risk owner:
- Audit commit/hash:
- Report version:
- Status: `PASS` only when every required check is complete.
