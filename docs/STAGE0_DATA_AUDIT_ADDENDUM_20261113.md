# Stage 0 Trading-Status Cache Audit (2026-11-13)

Status remains **BLOCKED**. A read-only inspection found that a legacy inference cache named `*_limit.npy` can be mistaken for an executable price-limit status source. The cache is not a historical suspension, price-limit, listing, or delisting panel.

## Reproduction and evidence

- Cache auditor: [`audit_legacy_limit_cache.py`](../scripts/audit_legacy_limit_cache.py)
- Machine report: [`legacy_limit_cache_audit_20261113.json`](../artifacts/outputs/legacy_limit_cache_audit_20261113.json)
- Candidate-source auditor: [`audit_local_status_candidates.py`](../scripts/audit_local_status_candidates.py)
- Candidate-source report: [`local_status_candidate_inventory_20261113.json`](../artifacts/outputs/local_status_candidate_inventory_20261113.json)
- Regression tests: [`test_legacy_limit_cache_audit.py`](../tests/test_legacy_limit_cache_audit.py) and [`test_local_status_candidate_audit.py`](../tests/test_local_status_candidate_audit.py)
- Cache directory: `D:\tool\dataset\source_data\infer_data_binary_cache`
- `index.pkl` SHA-256: `ee9884278d4dd64f238081f66a5777b9006ba00e241f777ef24e3d8ce551bf8d`
- Cache manifest SHA-256: `0e67391d60f34729a39c848e091c7d2d457df72ca96b4ed73a68d093ac37193e`

| Check | Result | Meaning |
|---|---:|---|
| Index records / securities | 3,673 / 3,673 | One inference sample per security |
| Index date | 2026-04-27 (one date) | Not a historical status panel |
| Boolean arrays | 3,673 arrays, each with 20 steps | Per-step dates are not stored |
| True entries | 4,514 / 73,460 | Cache feature counts; not daily limit-up events |
| Index-to-array final-step mismatches | 0 | Internal consistency only, not semantic or source validation |
| Source snapshot hashes | Not embedded or verified | No PIT source traceability |

## Field semantics

[`preprocess_infer_to_binary.py`](../data/preprocess_infer_to_binary.py) copies the JSON feature `near_limit_up` into `*_limit.npy`. The feature builder in `data_source/2.get_train_feature_json.py` defines `near_limit_up` as a proximity feature based on the upper-limit price and a 3% threshold. It is not the `is_limit_up` state and contains no actual upper/lower limit price, suspension, listing, or delisting status. The filename is misleading for execution use. Stage 0 status loaders must require an independent PIT snapshot with explicit event fields, decision-date visibility, source version, and hashes.

## Other local candidate-source inventory

The reproducible inventory inspected 33 JSON files under known candidate patterns. All parsed, but none contained per-security status records. Specifically:

- `D:\tool\dataset\kpl_data` contains 11 `limit_up_list.json` files dated 2026-05-11 through 2026-05-24. Each is a 2-byte empty JSON object (`{}`).
- `D:\tool\dataset\logs` contains 22 `v1_daily_limit_strength_data_*.json` files dated approximately 2025-04-18 through 2025-05-11. They contain aggregate limit-up counts, continuous-limit-up counts, summary lists, and sentiment scores, not per-security limit prices or tradability status.
- Sampled JSONL rows in the two local quant-data directories contain security identifiers and market-data structures, but the sampled rows have no explicit suspension, listing/delisting, or price-limit status fields. This limited sample does not prove complete directory-wide semantics and is not an independently sourced status event table.

These are limited local candidate checks; no source capable of clearing the Stage 0 status-data gate was found.

## Status-snapshot loader hardening

The explicit status loader in [`data/trading_status.py`](../data/trading_status.py) now rejects empty snapshots, mixed trade dates, and a date that differs from an optional requested date. It also rejects non-finite, boolean, or inverted raw upper/lower price limits. This prevents an empty file or malformed price bound from being treated as a valid daily status panel. Regression coverage is in [`test_corporate_actions.py`](../tests/test_corporate_actions.py). These structural checks still do not establish full-universe coverage, source licensing, independent accuracy, or PIT validity.

## Development impact

The legacy cache may be used for diagnostics of the older prediction feature pipeline. It must not be used for execution eligibility, historical limit-up/limit-down replay, suspension detection, ADV cleaning, or T+1 release decisions. Its 20-step arrays cannot be mapped to specific historical dates because timestep dates and source lineage are absent. Historical trading status, the PIT security master, and corporate actions remain unresolved. No PPO training or final OOS evaluation was started.

The cache auditor reads the project-generated `index.pkl` with `pickle.load`; run it only against a trusted local cache. Source datasets were not modified.
