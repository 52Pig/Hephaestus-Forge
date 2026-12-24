# Implementation Status

This document is the delivery status for the A-share hierarchical RL prototype. It is intentionally separate from the design specification so that a passing unit test cannot be mistaken for a data or trading approval.

## Delivered

- Version 2.6.0 daily record schema, semantic validator, sample record, and reproducible rollout context.
- Account ledger with T+1 sellable-share handling, idempotent fills/events, cash/NAV accounting, and order-scoped minimum commission.
- Prototype execution adapter with raw-price NAV, lot rounding, single-name and industry caps, cash buffer, and separately classified T+1, limit, participation, and ADV-unavailable quantity gaps. Regression coverage confirms partially sellable positions preserve both the executable order and the T+1-blocked remainder.
- Shared-state high policy and sequential low allocation policy. The low policy records permutation, per-step remaining exposure, caps, gates, Beta factors, and exact action-density terms.
- Low-policy replay of the saved autoregressive action under current parameters, including factor masks and entropy terms for PPO.
- Factorized PPO update supporting either one transition advantage per sample or one advantage per action factor, with explicit factor masks.
- Reproducible rollout records containing replayable actions, masks, values, policy version, option timing, and state hashes; option returns support actual/truncated K-step bootstrap.
- Atomic checkpoint save/load with model, optimizer, RNG, data/feature lineage, risk-budget version, seed, and train/validation period metadata; deterministic validation checkpoint selection under frozen risk limits.
- Atropos broker-side incremental minimum commission correction and regression coverage for partial fills.
- Deterministic replay contract documenting a fixed raw-price fixture, execution-mode requirements, tolerances, and pass criteria; the focused Forge/Atropos fixture now emits normalized daily JSONL from both engines and passes the production comparator for partial fills, minimum commission, T+1 settlement/sellability, cash, positions, and close NAV.
- Hermes read-only shadow runner in `execution/portfolio_shadow.py`; it builds the same broker-neutral intents as the production decision engine, records a stable input hash, detects changed inputs under a reused cycle ID, marks exact repeats, and returns structured failure records without any path to `OrderManager.submit`.
- Centralized high/low critics with counterfactual and factor-level advantage diagnostics.
- In-memory hierarchical training coordinator that validates decision-ID alignment, fits both critics, injects detached factor advantages, and then runs the two PPO updates.
- Pure in-memory critic-batch materializer from immutable rollout metadata. It requires all point-in-time features, masks, and ledger-derived targets to be recorded by the producer; it never infers targets from rewards.
- Durable append-only 2.6.0 daily-record store with schema/semantic validation before fsync, duplicate decision-id idempotency, changed-content rejection, restart recovery, and deterministic conversion back to `HierarchicalRollout`; the production episode runner enforces one rollout identity and chronological records.
- Hierarchical PPO update orchestration from durable daily records: validates seed and low-policy identity, refuses to infer missing centralized-critic inputs, checks decision alignment, performs the coordinated critic/PPO update, and writes a resumable policy/optimizer/critic/RNG checkpoint plus an atomic JSON audit record. Restore validates checkpoint lineage before loading all optimizer states.
- Critic batch semantic guards for action indices, legal categorical probabilities, candidate masks, finite option/daily targets, and bounded low-level gate/fraction inputs; regression tests cover rejected malformed batches.
- Synthetic 10,000-symbol inference benchmark: end-to-end 239.75 ms and peak RSS about 571 MB on the development host. This is an engineering smoke test only; acceptance status is `NOT_EVALUATED`.
- Strict market-data contract in `data/market_data_contract.py`: raw share volume/CNY amount are preserved for execution, valuation, ADV and participation; composite `adj_factor` is ignored by the execution path, and split-adjusted volume requires an explicitly audited split-only factor.
- Raw bar normalization rejects invalid trade dates and internally inconsistent OHLC values before downstream use; this is covered by regression cases for ISO and compact dates.
- Strict CSV daily-bar loading now requires an explicit exchange-qualified symbol, preserves source SHA-256, rejects duplicate/non-monotonic dates, and writes malformed rows to a deterministic quarantine report. A quarantined file cannot be treated as a complete training series. The loader has a CLI for producing the report and a `require_clean()` gate for callers.
- Persisted `MarketSnapshot` objects now have a hash-verified loader, and snapshot construction rejects any source update later than the feature cutoff.
- Strict corporate-action event contract and loader now require signed cash/share deltas, effective date, source reference, and SHA-256 provenance. Detector CSVs are audited as evidence only and cannot be promoted into the ledger.
- Explicit historical trading-status contract now requires point-in-time listing, suspension, delisting, and raw price-limit fields with source provenance; no status is inferred from missing bars or returns.
- PIT metadata loading now normalizes exchange-qualified symbols with a versioned mapping, parses ST names under `prefix_st_v1`, and quarantines empty industry, future-update, duplicate, and malformed JSONL rows. It does not claim historical ST effectiveness or industry completeness.
- Experimental Hermes integration seam in `D:\tool\pycharm_workspace\Hermes\execution\hierarchical_policy_adapter.py`: loads a real Forge bundle into an explicitly constructed policy, calls both actors with an injected feature builder, enforces the high-level LONG pool, reserves target budget for retained FLAT positions, and hashes the input context. `tests/test_hermes_bundle_bridge.py` verifies this path through order planning, T+1 blocking, closed submission gate, idempotent paper submission and simulated fill. The fixture uses synthetic features and test parameters; it does not supply a production feature builder or demonstrate investment performance. `execution/hierarchical_dry_run.py` is a simpler mock-policy planning check with no gateway submission.

## Prototype boundaries

The Forge execution adapter fills one order immediately and is not a market matching engine. Pending order behavior, queue priority, realistic partial fills, intraday liquidity, and broker connectivity must be validated through Atropos before any performance claim. The production update API is connected to the durable record boundary, but its historical producer remains open: it must build records and critic inputs from point-in-time feature snapshots and the Atropos ledger, recompute current-policy probabilities from frozen snapshots, and persist the complete source lineage. The API rejects records without those inputs rather than silently fabricating them.

## Hard gates still open

1. Stage 0 data audit: point-in-time universe/delist history, industry/ST/listing status, corporate actions, raw versus adjusted price/volume units, halts and price limits.
2. Broader Forge-versus-Atropos deterministic replay coverage remains open. One focused canonical JSONL fixture passes, but price-limit/suspension behavior, participation, corporate actions, additional partial-fill fee boundaries, and direct full-trace export from the production adapters still need parity coverage.
3. Rule-based no-RL baseline and capacity/turnover gate on an untouched evaluation period.
4. Production batch materialization from audited historical episodes, validation checkpoint selection wired into multi-seed runs, seed aggregation, and leakage checks. Durable record reconstruction and one-rollout-to-joint-PPO orchestration are implemented; a producer still has to populate records and critic inputs from audited point-in-time snapshots and Atropos execution traces.
5. Hermes production integration and operational recovery. The experimental bundle bridge has a synthetic paper integration test, but is not wired into `run.py`. An audited feature builder/normalizer, persistent high-option scheduling, pending-order and locked-holding risk budgets, industry/ADV/participation checks on actual holdings, snapshot freshness and atomic account capture remain required. QMT account field parity, connected-account reconciliation and a real broker order/fill cycle remain unverified. Target-level caps do not establish that the post-fill account obeys those caps when exits cannot fill.

The market-data contract tests are now part of the unit suite, but they do not
clear the underlying Stage 0 source audit. The 2026-11-09 full daily-bar scan
found malformed volume/amount rows, OHLC anomalies, and extensive missing
`adj_factor` values; see [the audit addendum](STAGE0_DATA_AUDIT_ADDENDUM_20261109.md).
The source-specific volume-unit and minute-boundary evidence is still required
before historical training.

Until these gates are recorded as passing in a new audit report, the project must not freeze a final holdout, report stable returns, or authorize live orders. The current Stage 0 report remains `BLOCKED`; the 2026-11-08 inventory rerun is recorded in [the rerun addendum](STAGE0_DATA_AUDIT_ADDENDUM_20261108_RERUN.md), with the later daily-bar scan in [the 2026-11-09 addendum](STAGE0_DATA_AUDIT_ADDENDUM_20261109.md).

## Verification (2026-11-08)

- Forge `python -m pytest tests -q`: 68 passed, 1 skipped, including daily-record durability, production episode resume, update-orchestration fail-closed checks, the cross-engine JSONL fixture, and the Hermes bundle bridge.
- Atropos `python -m pytest tests -q` (with workspace parent on `PYTHONPATH`): 72 passed.
- `python scripts/validate_rl_daily_record.py examples/rl_daily_record.sample.json`: PASS, including target-gap reconciliation and 2.6.0 rollout metadata invariants.
- `python -m compileall -q training inference scripts`: PASS.
- Additional bridge verification: `python -m pytest tests/test_hermes_bundle_bridge.py -q`: 1 passed on the local Forge/Hermes workspaces. The test skips if Hermes is absent; `HERMES_ROOT` can identify another checkout.
- Hermes focused checks: `python -m pytest test/test_hierarchical_policy_adapter.py test/test_portfolio_pipeline.py test/test_portfolio_shadow.py test/test_order_protocol.py test/test_multi_gateway.py test/test_recovery.py -q`: 45 passed.
- These checks exercise unit and contract behavior only. They do not clear Stage 0, establish a historical data-to-training run, prove broad Forge/Atropos replay equivalence, or authorize Hermes shadow/live execution.

## Verification (2026-11-09)

- `python -m pytest tests -q`: 95 passed, 1 skipped.
- `python -m compileall -q scripts data environment models training inference`: PASS.
- `scripts/audit_stage0_dataset.py` streamed all 8,634,059 daily-bar rows across 5,165 files. The new row-quality checks passed on synthetic boundary cases; source findings and limitations are recorded in [the 2026-11-09 audit addendum](STAGE0_DATA_AUDIT_ADDENDUM_20261109.md).
- The audit remains diagnostic. No source data was repaired, no Stage 0 gate was promoted, and no PPO training or final holdout was enabled.
- Real-file smoke test: `000060.csv` produced `outputs/quarantine_000060_20261109.json` with one quarantined row and a non-zero process status, proving malformed source data cannot be mistaken for a clean series.
- Real metadata smoke test: `metadata_20200102.jsonl` produced 3,836 accepted rows and 33 quarantined empty-industry rows with a non-zero process status; the report is `outputs/pit_metadata_20200102_20261109.json`.
- Full PIT metadata scan: 1,080 snapshot files, 3,991,669 accepted rows, 35,942 quarantined rows, all due to missing industry; the manifest and per-file results are in `outputs/pit_metadata_inventory_20261109.json`. This confirms the industry source remains a Stage 0 blocker.
- Fixed minute-source grid: 14/40 cells matched; 26 cells lacked at least one source or daily bar, while the matched historical/current minute volume ratio was consistently 100x. This is diagnostic evidence only and does not authorize mixing the sources.

## Verification (2026-11-11)

- Forge `python -m pytest tests -q`: 101 passed, 1 skipped.
- Atropos `python -m pytest tests -q`: 72 passed.
- Forge `python -m compileall -q data environment scripts tests`: PASS.
- Corporate-action detector audit wrote `outputs/corporate_action_candidate_audit_20261111.json`: 4 source files, 493 rows total; all are explicitly marked unusable as a ledger because they lack signed event deltas and traceable event sources.
- Corporate-action ledger tests cover cash credit, bonus shares, rights subscription, idempotent replay, negative/incomplete events, and trading-status field requirements.
- `AccountLedger.apply_corporate_action()` now accepts only the validated source-traceable event object, preventing generic mapping drift at the production replay boundary. `scripts/audit_trading_status_snapshots.py` provides a fail-closed audit entry for explicit PIT status snapshots.
- Added pure Stage 1A metrics and gate evaluation in `evaluation/baseline_metrics.py`; it requires a complete NAV path and explicit target-gap fill evidence, and reports CAGR, drawdown, volatility, Sharpe, active/filled turnover, T+1/limit blocks, and fill ratio without inventing missing values.
- Added a fail-closed Stage 1A report builder with hashed provenance checks, validated Schema 2.6.0 JSONL, originating target-gap-to-fill attribution, aligned Top-50/candidate/validation-selected rule comparison, 63-session score blocks, 252-session rolling windows, and the preregistered paired moving-block bootstrap. Its checked-in manifest is intentionally blocked and cannot represent evidence that does not exist.

## Verification (2026-11-13)

- Forge `python -m pytest tests -q`: 107 passed, 1 skipped.
- Atropos `python -m pytest tests -q`: 72 passed.
- Forge `python -m compileall -q data environment evaluation scripts training inference tests`: PASS.
- All four Stage 1A JSON Schemas parse and the blocked example manifest validates structurally.
- Template CLI smoke test generated [outputs/stage1a_report_20261113.json](../artifacts/outputs/stage1a_report_20261113.json) with status `INCOMPLETE`, listing missing audit attestations and placeholder inputs. The non-zero exit is expected and confirms missing evidence cannot pass the gate.
- No historical Stage 1A strategy evaluation or PPO training was run; Stage 0 remains `BLOCKED`.


## Verification (2026-11-13, legacy status-cache audit)

- The legacy inference cache contains 3,673 symbol rows for 2026-04-27 and 3,673 boolean arrays of length 20 (4,514 true entries). The preprocessing source copies `near_limit_up`, a proximity feature, into a misleading `_limit.npy` filename.
- Added a reproducible read-only inventory tool and two regression tests. The inventory is self-consistent, but has no per-timestep date mapping or source snapshot lineage and is explicitly ineligible as PIT trading status.
- See [the 2026-11-13 Stage 0 addendum](STAGE0_DATA_AUDIT_ADDENDUM_20261113.md) and [machine report](../artifacts/outputs/legacy_limit_cache_audit_20261113.json). Stage 0 remains blocked.

- Expanded the 2026-11-13 read-only source inventory: 11 KPL limit-list files (empty JSON objects) and 22 limit-strength logs (aggregate-only) all parse, with no per-security status rows detected. The machine inventory records file hashes and remains diagnostic; see [candidate-source report](../artifacts/outputs/local_status_candidate_inventory_20261113.json).
- Latest validation after these audit additions: Forge `118 passed, 1 skipped`; Atropos `72 passed`; Hermes focused shadow/order integration `45 passed`; record-contract validation and Python compileall passed. These checks do not clear historical source-data gates.
- The explicit trading-status snapshot loader now rejects empty/mixed-date snapshots and invalid price bounds, with requested-date validation available at load time. This is a structural guard only; no historical source was accepted.
