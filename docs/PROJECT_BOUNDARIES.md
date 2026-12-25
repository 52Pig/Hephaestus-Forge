# Project Boundaries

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
