# Repository Map

## Project ownership

| Project | Owns | Does not own |
| --- | --- | --- |
| `quant_etl` | Raw PIT parsing, minute aggregation, sector processing, corpus generation, dataset acceptance | Model training and model export |
| `Hephaestus-Forge` | Accepted dataset loading, model training, training validation, checkpointing, ONNX export, TensorRT Engine export | Raw ETL, production inference, candidate generation, backtest reports |
| `Atropos` | Engine loading, model inference, candidate generation and backtest reports | Model training and raw data processing |

## Forge paths

| Path | Contents |
| --- | --- |
| `api/models` | Shared model components |
| `api/losses` | Shared objectives and loss functions |
| `api/layers` | Shared neural network layers |
| `api/metrics` | Domain neutral metrics |
| `api/contracts` | Dataset, artifact and release contracts |
| `api/exporters` | ONNX and TensorRT export adapters |
| `config/architecture` | Framework configuration |
| `config/<domain>` | Domain configuration |
| `data/` | Shared loaders and data contracts |
| `data/<domain>` | Accepted dataset loaders and domain contracts |
| `src/<domain>` | Domain models and training code |
| `scripts/validation` | Validation entrypoints |
| `scripts/position_manage` | Position-management audit and report tools |
| `tests` | Tests only |
| `utils` | Cross domain helpers |
| `docs` | Documentation and contract examples only |

The `output/` and `artifacts/` directories are local runtime locations and are ignored by Git.

## Local output

[Phase 1 ranking](PROJECT_BOUNDARIES.md#ranking-handoff) uses `output/rank/{model_family}/{model_version}/runs/{run_id}/release_manifest.json`. The optional accepted dataset directory below is not a required copy of the quant_etl training dataset.

| Path | Contents |
| --- | --- |
| `output/recall` | Recall logs, checkpoints, exports and reports |
| `output/rank` | Ranking logs, checkpoints, exports and reports |
| `output/position` | Position-management logs, checkpoints, exports and reports |
| `output/architecture` | Framework diagnostics and architecture reports |
| `output/datasets/accepted` | Locally available accepted datasets |

Everything under the root `output/` directory is ignored by Git.
