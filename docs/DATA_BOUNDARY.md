# Data boundary

## Planned rank loader

```yaml
manifest: D:/tool/pycharm_workspace/quant_etl/output/rank/datasets/r1_20000104_20251231_001/manifest.json
expected_fingerprint: "<sha256>"
view: H
fold_id: fold_01
split: train
scope: market
chunk_rows: 128
num_workers: 0
```

Resolve the immutable label path from groups.csv (current pilot `targets/y003/YYYYMMDD/labels.parquet`). Read it by column into in-memory label, validity and availability arrays. Use scope=market by default. Validate the PIT universe and ordered security IDs independently of recall. Read all listed A shares for each session, including unselected names, through contiguous chunks of initially 128 rows. Use eligibility and task-specific maturity masks. The 1/5/10-day tasks mature at the Shanghai exchange close on sessions T+2/T+5/T+10. The complete v2 ranking matures at T+5 close. Apply fold cutoffs separately and retain valid negatives. Never use file modification time. The f003 pilot estimates float capitalization from previous-session float shares and today's unadjusted close. Use dated SW2 references for historical training even if first-seen evidence is absent. Exclude invalid or late memberships and honor nulls for unavailable peer features and residuals. Record unverified revision history. Live parity is deferred until the inference source is rebuilt and does not gate historical dataset construction. Never read reference-only audit statistics as features. Normalize each task by its full-day valid count, backpropagate per chunk and accumulate over up to eight days. In market scope never truncate to 500, drop the tail or use cross-stock attention on arbitrary chunks. Verify coverage and chunk-size parity. Profile peak market days.

Phase 1 plans two scopes. `market` pretraining never reads pool files. For `pool`, pin `Atropos/output/rank_pipeline/pools/{pool_id}/manifest.json` and its digest. Map frozen date and security IDs to full-market rows before reading labels. Reject missing snapshots, duplicate or unmapped IDs and late inputs. Keep genuine empty sessions. Restrict loss to selected rows, retain market-wide targets and transforms. Train the three classification heads and ranking head together. Aggregate ranking loss and validation Top20 across the entire session, never inside chunks. Use membership only for sample selection. Never feed membership, route ranks or pool statistics into the network. Evaluate daily overlap with global v2 Top20 on market validation for pretraining and on the same frozen pools for final comparison. Use only fold-local parents and mature training labels. Verify identical outputs for each stock under different inference batch compositions. Evict unused shards after transfers complete and keep one split iterator open at a time.

Cap process-tree RAM at min(32 GiB, available minus 8 GiB), including a shared cache of at most 12 GiB and at most two prefetched batches. Cap GPU usage at min(20 GiB, free minus 3 GiB). Profile each architecture and input configuration through first optimizer step, validation and separate export before full training. Reject insufficient budgets. Log per-step peaks and free memory in logs/resources.jsonl. Stop prefetch on pressure, recheck every five seconds for up to 30 seconds, then abort if unresolved. Resume only from a complete optimizer update.

The Phase 1 rank loader takes the complete 2000–2025 day index. Under `output/rank/{model_family}/{model_version}/runs/{run_id}/splits/{fold_id}/`, write `train.csv`, `validation.csv`, `test.csv` as dated references to `metadata/groups.csv` and a `manifest.json` containing source and split hashes, cutoffs, counts, exclusions and maturity masks. Reject overlapping or out-of-order partitions within a fold. Do not duplicate features or modify the upstream dataset.

The `data/` package contains shared loaders, point-in-time contracts, market-data validation, and runtime dataset adapters used by active Forge entrypoints.

New data processing for the Word2Vec project belongs to `quant_etl`. Forge must not parse raw minute-level files, build sector membership histories, aggregate daily sentences, or regenerate the training corpus. New Forge code may only load an accepted dataset and its manifest for training and validation.

For [Phase 1 ranking](PROJECT_BOUNDARIES.md#ranking-handoff), configure the accepted training manifest in quant_etl and read its partitions in place. Never regenerate missing partitions or search for another version. Keep new Forge outputs and caches under the local `output/` tree. The `data/` package contains only source code and contracts. Generated files stay outside Git.

Resolve `features/`, `targets/` and `metadata/` inside the accepted version root. Use `metadata/files.jsonl` to validate dependencies. Reject references to temporary runs or other versions. For ranking window indices, follow the manifest by role. New daily `*_ref.npz` files use DEFLATE and contain one little-endian int32 array named `ref`. Load only the required day and family with `with np.load(path, allow_pickle=False) as archive: ref = archive["ref"]`. Check shape and dtype, close the archive and release arrays after use. Memory mapping applies only to legacy `.npy` references. Do not expand archives to disk. Feature Parquet uses ZSTD with byte-stream split on selected floats. Read only requested columns and row groups.
