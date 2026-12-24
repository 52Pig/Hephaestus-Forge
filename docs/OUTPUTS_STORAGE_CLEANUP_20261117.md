# outputs Storage Cleanup (2026-11-17)

This cleanup keeps strategy summaries, validation reports, equity curves, and risk analyses while removing generated JSONL intermediate and detail files that can be rebuilt from retained inputs and experiment scripts. The full file list is recorded in [`storage_cleanup_manifest_20261117.json`](../artifacts/outputs/storage_cleanup_manifest_20261117.json).

## Space recovered

- Before: approximately 73.52 GiB.
- Removed: 190 JSONL files, approximately 68.85 GiB.
- After: approximately 4.67 GiB.
- Raw data, the V20 rerun source cache `v19_execution_cache_2017_2025`, summaries, CSV exports, images, and model reports were retained. No JSONL files remain under `outputs/`.

## Retained strategy evidence

- `v20_low_volatility_walkforward/`: Top-K walk-forward out-of-sample report, daily returns, bootstrap results, and release gate. Standard and stress Sharpe remain below 0.8; `go_live=false`.
- `v20_benchmarks/low_volatility_liquid_top20/` and `v20_low_volatility_top20_stability_audit.json`: the highest observed return candidate and its stability audit. Top-20 average exposure is about 96.5%, above the 80% research limit, with returns concentrated in 2024. It is retained only as an exploratory comparison.
- `v20_benchmarks/low_volatility_v2_results/`: standard and stress results for a lower-risk baseline.
- Market benchmark summaries and smaller audit reports remain available for comparison.

No candidate is certified as a strategy that passes all risk and deployment gates. Stage 0 data requirements remain blocked.

## Reproduction impact

The removed JSONL files were generated signals, execution feeds, and prediction details under the output directory, not original market data. To inspect a transaction-level trace again, rerun the applicable experiment from retained inputs. For V20, run the walk-forward command before the rebalance command in [`V20_PLAN.md`](V20_PLAN.md) and the [experiment README](../experiments/2026Q4/v20/README.md).
