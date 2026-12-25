# Repository Map

## Project ownership

`quant_etl` owns raw-data parsing, minute-level aggregation, sector processing, corpus generation, and dataset acceptance.

`Hephaestus-Forge` owns accepted-dataset loading, model training, evaluation, checkpoint management, ONNX export, TensorRT Engine export, and release manifests.

`Atropos` owns Engine loading, model inference, candidate generation, and backtest reports.

## Model ownership

| Path | Responsibility |
| --- | --- |
| `src/recall/` | Recall model implementations |
| `src/rank/` | Ranking model implementations |
| `src/position_manage/` | Position, portfolio, and policy implementations |
| `api/models/` | Cross-business model components |
| `api/losses/` | Cross-business losses and objectives |

Models are placed according to the business behavior they implement. Training code may compose models from more than one business package, but the model remains owned by its business package.

Recall families currently use `src/recall/xnet/`, `src/recall/text_embedding/`, and `src/recall/word2vec/`. Shared recall orchestration and unrelated recall models remain directly under `src/recall/`.

Training code follows the same ownership rule. Recall training lives under `src/recall/`, position-management training lives under `src/position_manage/`, and no top-level `src/training/` package is maintained.

## Data ownership

| Path | Responsibility |
| --- | --- |
| `data/common/` | Shared data loaders, contracts, and compatibility adapters |
| `data/recall/` | Recall dataset contracts and accepted-data loaders |
| `data/rank/` | Ranking-side source and dataset utilities |
| `data/position_manage/` | Position-management data utilities |

The data layer belongs at the repository root. `src/data/` must not be recreated. Raw-data parsing and corpus generation remain owned by `quant_etl`, so Forge does not keep a `data/recall/sources/` directory.

Position-management simulation and evaluation live under `src/position_manage/environment/` and `src/position_manage/evaluation/`. They evaluate portfolio decisions and execution records. They do not produce Atropos backtest reports.

Operational scripts are grouped under `scripts/validation/`, `scripts/inference/`, and `scripts/position_manage/`. Bash wrappers in those directories are the supported command-line entrypoints. ETL, scraping, deployment of Atropos, backtest, and historical experiment scripts are not kept in Forge.

## Runtime artifact rule

Accepted datasets, checkpoints, exported models, logs, caches, and reports belong under local ignored output directories. Source code, configuration, contracts, and documentation are versioned.
