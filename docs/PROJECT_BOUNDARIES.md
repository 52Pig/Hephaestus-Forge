# Project Boundaries

## Ranking handoff

Phase 1 requires a single unsplit 2000–2025 dataset. `manifest.json` covers the full period. Forge owns the chronological training, validation and test split. Freeze boundaries before fitting, keep each session intact and mask labels unavailable at the applicable cutoff. Fit only on training data, select on validation, then evaluate the locked model on test data. Record prior use of historical dates.

Pretrain on the full PIT market. Compare the frozen parent, pool-only training from scratch, pool fine-tuning and matched-step market continuation on identical frozen Atropos pools. Freeze selection before the final chronological test. Record fold-specific parent hashes and pool fingerprints. See [loader modes](DATA_BOUNDARY.md#planned-rank-loader).

The Phase 1 training contract reads `quant_etl/output/rank/datasets/{version}/manifest.json` directly through a configured, read-only path. Verify acceptance, schema, version and hashes before loading. Do not select the newest directory or copy the dataset into Forge.

Write each run under `Hephaestus-Forge/output/rank/{model_family}/{model_version}/runs/{run_id}/`. Keep logs, checkpoints, ONNX and TensorRT exports and training reports in `logs/`, `checkpoints/`, `exports/` and `reports/` respectively. Publish `release_manifest.json` at the run root only after validation. Resolve release paths relative to that root. Atropos reads the released Engine and a restricted as-of feature projection, then writes its own predictions and account reports. No generated files belong in Git.

Use model_family for the network family and model_version for architecture and input/output revisions. Allocate a fresh run_id for retraining or rebuilding a signed release. Reference the parent run and weight digest for rebuilds. Keep checkpoints/{fold_id}/ and exports/{fold_id}/{build_id}/ separate. Bind each release to its market data components, view and projection hashes, configuration, effective intervals, transforms, hardware, CUDA, TensorRT, precision and artifact hashes. Publish once and keep the run immutable.

Read full-market labels.parquet by projected columns. No persistent dataset copies or split-specific feature caches. Forge for pool experiments and Atropos for inference join candidates to the same-day full-market row index in `metadata/universe/`.

Budget all concurrent writers per volume before launch and before checkpoint or export writes. Reserve max(20 GiB, 5% of volume capacity) beyond projected peak including staging. Stop safely if insufficient. Keep one rotating resumable checkpoint per active fold. Stage weights only at scheduled monitoring steps until locked test replay and curve verification finish. Keep the best weights, accepted exports, metrics and all signed dependencies. Reclaim only unreferenced temporary files owned by the run. Never prune previous releases automatically.

These paths specify the planned ranking integration. They do not change the Word2Vec entrypoint.

## Project ownership

| Project | Owns | Does not own |
| --- | --- | --- |
| `quant_etl` | Raw PIT parsing, minute-level aggregation, sector processing, corpus generation, dataset validation and acceptance | Model training and model export |
| `Hephaestus-Forge` | Accepted dataset loading, model training, training validation, checkpointing, ONNX export and TensorRT Engine export | Raw ETL, production inference, candidate generation and backtest reports |
| `Atropos` | Engine loading, production inference, candidate generation and backtest reports | Model training and raw data processing |

## Dataset acceptance contract

Forge training must consume a dataset that `quant_etl` has published and marked accepted. The release manifest must identify at least:

```text
dataset_version
dataset_fingerprint
source_fingerprints
membership_fingerprint
feature_schema_version
trigger_type
trigger_threshold_version
start_date
end_date
acceptance_status
```

A missing or non-accepted status, missing fingerprint, input hash mismatch, or incompatible schema/version must stop training. Forge must not reconstruct event baskets or sector membership from raw market files.

## Training and export contract

Forge owns accepted-data loading, training splits, vocabulary construction when required by the accepted dataset contract, checkpoint management, export validation, and release manifests. Training implementations stay under their business domain in `src/recall/`, `src/rank/`, or `src/position_manage/`.

A model release manifest delivered to Atropos must identify at least:

```text
model_family
model_version
checkpoint_path
onnx_path
engine_path
engine_sha256
dataset_version
dataset_fingerprint
feature_schema_version
vocabulary_version
export_config
validation_report
```

Before release, validate the checkpoint, exported model structure, artifact checksums, and output consistency on fixed fixtures. Atropos consumes Engine artifacts and the release manifest. Training checkpoints are not production inference inputs.

The Word2Vec recall entrypoint is `scripts/recall/train_word2vec.py`. It validates the published manifest, records data lineage and configuration in `output/recall/word2vec/release_manifest.json`, writes outputs under the recall path, and has focused loader tests. New entrypoints must follow the same contract.

## Inference boundary

Atropos owns production inference, candidate generation, execution integration, and backtest reporting. Forge may validate its own training and export artifacts, but it must not add production inference or backtest code.

## Repository boundary

`docs/` contains documentation, JSON Schema files, and JSON examples only. Source code belongs in `api/`, `data/`, `src/`, `scripts/`, `tests/`, or `utils/`. Runtime datasets, logs, caches, checkpoints, model binaries, reports, and virtual environments remain local and ignored by Git.

## Change review

Every new file must identify its owning domain, input contract, configuration path, command entrypoint, output path, and validation command. A new top-level directory or cross-domain package requires an architecture document update in the same change.
