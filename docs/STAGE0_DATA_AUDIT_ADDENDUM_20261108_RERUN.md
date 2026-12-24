# Stage 0 Inventory Rerun Addendum (2026-11-08)

Status: **BLOCKED. This is a read-only inventory rerun, not Stage 0 sign-off.**

Machine output: [`stage0_inventory_20261108_rerun.json`](../artifacts/outputs/stage0_inventory_20261108_rerun.json), generated 2026-11-08 13:19:58 +08:00 with `audit_kind=read_only_coverage_inventory_not_stage0_signoff`. It records directory coverage and deterministic parse samples. It does not certify point-in-time correctness, field units, corporate actions, or execution replay.

## Confirmed inventory

| Source | Observed | Audit implication |
|---|---|---|
| `source_data/quant_data` | 2,186 non-empty daily snapshots, 2017-01-03 through 2025-12-31 | Filename coverage and sampled JSON parsing do not establish that all fields were observable on each decision date. |
| `quant_data` | 605 files, 582 non-empty, 23 empty; latest non-empty date 2026-09-21 | Empty files remain missing data, not zero volume or suspension evidence. |
| `csv_data` | 5,165 CSV files; sampled rows contain OHLC, volume, amount, and sometimes `adj_factor` | Units, corporate-action completeness, delisted coverage, and factor semantics remain unaudited. |
| PIT industry snapshots | 1,080 files, 4,027,611 rows, 35,942 empty industry values (0.89239%) | Coverage gaps and unknown industries still prevent accepting the industry cap as audited. |
| `baostock_qfq_daily_2017_2021` | 4,426 files | Its coverage and adjustment/event semantics have not been reconciled to the universe or NAV ledger. |
| `stock_pools.json` / `index_pools.json` | 3,652 / 609 current entries; neither has a `.meta` key | These files do not prove historical membership or delisted security coverage. |

The inventory lists `source_data/a_share_metadata`, `source_data/csv_data`, and `source_data/baostock_qfq_daily_2017_2021` as absent paths. Similar-named data exists elsewhere under the dataset root, but that does not establish the expected source, provenance, temporal semantics, or interchangeability.

## Blocking evidence still required

1. Reconstructible point-in-time universe, delisting, listing date, ST status, and industry assignments with effective dates and independent spot checks.
2. Corporate-action events sufficient to update shares/cash and NAV, including delisting settlement; adjusted prices alone are not an account ledger.
3. Verified raw `volume` share units and `amount` CNY units, plus a versioned reconciliation of both minute sources, including 09:30/09:31 auction handling.
4. Audited suspension, price-limit, and tradability state as known at each execution time.
5. Per-order Forge/Atropos agreement for fills, fees, cash, T+1 sellable shares, and close NAV.

Execution and liquidity accounting must use raw unadjusted prices, share quantities, and traded amount. A separate split-adjusted volume feature may be introduced only after isolating and validating the share-unit factor and its point-in-time availability. A composite forward-adjustment factor must not be applied to traded volume or amount.

Until the above evidence is produced and reviewed, do not freeze training/validation/final-test dates, start PPO training on this historical source, or claim strategy performance. This inventory only supports engineering follow-up and source discovery.
