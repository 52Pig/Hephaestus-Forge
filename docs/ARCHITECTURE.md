# Forge repository architecture

## Repository areas

| Path | Responsibility |
| --- | --- |
| `api/` | Domain neutral, reusable model components, losses, metrics, exporters, contracts, and runtime support |
| `src/` | Business models, recall, ranking, position management, training, evaluation, inference, and compatibility code |
| `config/` | Architecture-level and business-level configuration |
| `docs/` | Architecture, contracts, plans, change records, and archived historical material |
| `scripts/` | Training, evaluation, deployment, and operational entry points |
| `tests/` | Unit and contract tests |
| `utils/` | Shared utilities |

`quant_etl` owns raw data processing and Word2Vec corpus generation. Forge consumes accepted datasets, trains and evaluates models, and exports ONNX or TensorRT Engine artifacts. `src/data/` contains loaders and compatibility adapters. It does not implement the upstream ETL pipeline.

## Business layer

Business code belongs under `src/recall/`, `src/rank/`, or `src/position_manage/`. Each business area owns its model assembly and business-specific training behavior. Business code may import shared capabilities from `api/` and training orchestration from `src/training/`.

## Public API packages

`api/` holds capabilities that are independent of a single business area.

| Path | Responsibility |
| --- | --- |
| `api/models/` | Reusable model components and model building blocks |
| `api/layers/` | Low-level neural-network layers shared by models |
| `api/losses/` | Reusable loss functions and training objectives |
| `api/metrics/` | Domain-neutral evaluation metrics |
| `api/exporters/` | ONNX and TensorRT export adapters and validation |
| `api/contracts/` | Shared schemas, manifests, and typed input/output contracts |
| `api/runtime/` | Device, model loading, and inference runtime utilities |

Public API packages must not import business packages or `quant_etl`. Business-specific model composition belongs under the relevant `src/` business area. Add a public API capability when it is reused across business areas or forms part of the Forge-to-Atropos artifact contract.

## Configuration layout

Configuration files are grouped by scope under `config/`.

```text
config/
├── __init__.py
├── architecture/
│   ├── test_minimal.yaml
│   └── legacy/
│       └── config.ini
└── business/
    ├── recall/
    │   ├── config.yaml
    │   ├── config_2025.yaml
    │   └── ...
    ├── rank/
    └── position_manage/
        ├── hierarchical_rl_feature_manifest.template.yaml
        ├── hierarchical_rl_risk_budget.template.yaml
        └── hierarchical_rl_runtime.template.yaml
```

`architecture/` is for settings that configure Forge itself or provide framework-level test and compatibility defaults. `business/recall/`, `business/rank/`, and `business/position_manage/` contain settings owned by each business area. A business configuration must not be placed in the architecture directory. When a new business area needs configuration, add it under its named business directory.

The current general model training YAML files are grouped under recall because the existing trainer and model family consume them. The hierarchical RL feature, risk, and runtime templates are grouped under position management because they define the account decision policy and its runtime contract. The rank directory is reserved for ranking-specific settings as that business area is implemented.

## Development rules

- Put reusable model building blocks in `api/models/` or `api/layers/`.
- Put reusable objectives and loss functions in `api/losses/`.
- Put reusable training orchestration in `src/training/`.
- Put business-specific models and configuration in their corresponding `src/` and `config/business/` areas.
- Keep datasets, checkpoints, exported models, and run results under ignored runtime output locations.
- Update this document when adding a repository area or changing a package boundary.
