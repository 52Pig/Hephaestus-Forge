# Hephaestus-Forge Repository Map

Hephaestus-Forge is the model-training and model-export project in the three-project pipeline.

## Ownership

`quant_etl` owns raw-data parsing, minute-level aggregation, sector membership processing, corpus generation, dataset manifests, and dataset acceptance.

`Hephaestus-Forge` owns loading an accepted dataset, model training, training evaluation, checkpoint management, ONNX export, TensorRT Engine export, and the model release manifest.

`Atropos` owns Engine loading, inference, candidate generation, and backtest reports.

Forge must not add raw-data ETL, regenerate the corpus, or produce the backtest report.

## Directory roles

| Directory | Role | Status |
| --- | --- | --- |
| `models/` | Reusable model implementations and model registry | Active |
| `models/components/` | Reusable neural-network components | Active |
| `training/` | Trainers, objectives, checkpointing, and training controls | Active |
| `evaluation/` | Offline training evaluation and validation reports | Active |
| `inference/` | Model loading and inference compatibility code | Active, separate from Atropos backtesting |
| `recall/` | Recall model code, including the planned Word2Vec consumer | Active domain area |
| `configs/` and `config.py` | Training and runtime configuration | Active, with legacy compatibility |
| `schemas/` and `examples/` | Input, output, and manifest contracts | Active |
| `docs/` | Architecture, contracts, plans, and operational documentation | Active |
| `tests/` | Unit and contract tests | Active |
| `data/` | Existing loaders and compatibility adapters | Legacy or contract-only; no new ETL |
| `experiments/` | Research and experiment entry points | Isolated research area |
| `archive/` | Frozen historical implementations and reports | Frozen |
| `scripts/` | Explicit operational utilities | Review before reuse |
| `environment/`, `position_manage/`, `rank/` | Existing model domains retained for compatibility | Existing domains |

## Runtime files

Datasets, checkpoints, logs, caches, plots, HTML snapshots, CSV/JSONL exports, ONNX files, and TensorRT Engine files are runtime artifacts. They belong under local `output/` or `artifacts/` paths and are excluded from Git. Source code, configuration, schemas, examples, and project documentation belong in Git.

## Word2Vec implementation order

1. Implement a loader that consumes only the accepted `quant_etl` corpus and manifest.
2. Validate manifest fingerprints, row counts, token counts, and schema before training.
3. Train and evaluate the Word2Vec baseline in Forge.
4. Export and validate ONNX and TensorRT Engine artifacts.
5. Publish the model manifest for Atropos to consume.
