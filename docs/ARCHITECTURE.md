# Hephaestus-Forge Architecture

Hephaestus-Forge loads accepted datasets, trains models, evaluates training results, and exports ONNX and TensorRT Engine artifacts. Raw-data ETL and corpus generation belong to `quant_etl`. Engine inference and backtest reporting belong to `Atropos`.

## Repository layout

```text
api/
  models/                         Reusable model components
  layers/                         Reusable neural-network layers
  losses/                         Reusable losses and training objectives
  metrics/                        Domain-neutral metrics
  contracts/                      Dataset, artifact, and manifest contracts
  exporters/                      ONNX and TensorRT export adapters
  runtime/                        Device and model-runtime helpers
config/
  architecture/                   Forge-wide framework configuration
  business/recall/                Recall configuration
  business/rank/                  Ranking configuration
  business/position_manage/       Position-management configuration
src/
  recall/                         Recall models and composition
  rank/                           Ranking models and composition
  position_manage/                Position and portfolio models
    environment/                  Trading environment, ledger, execution, and rewards
    evaluation/                   Position and portfolio evaluation metrics
data/
  common/                         Shared data loaders and data contracts
  recall/                         Recall dataset contracts and accepted-data loaders
  rank/                           Ranking-side source and dataset utilities
  position_manage/                Position-management data utilities
  evaluation/                     Offline evaluation
  inference/                      Forge-side artifact loading
scripts/                          Operational and deployment scripts
  validation/                    Dataset and position-contract validation
  inference/                      Forge inference entry points
  position_manage/                Position-management training and evaluation entry points
  README.md                       Shell entrypoint usage
tests/                            Unit, integration, and contract tests
utils/                            Shared utility code
docs/                             Architecture and operational documentation
```

## Package boundaries

- `src/recall/` owns recall models directly. Model families use clear file prefixes such as `multi_target_predictor`, `xnet`, and `text_embedder`.
- Recall model families may use dedicated subdirectories under `src/recall/`. Current family directories are `xnet/`, `text_embedding/`, and `word2vec/`. Unrelated recall code remains directly under `src/recall/`.
- `src/rank/` owns ranking models directly. Model families use clear file prefixes such as `AifmFavRankHstuBaseFixGRPO` and `aifm_rough_sort`.
- `src/position_manage/` owns position models directly. Model families use clear file prefixes such as `portfolio_optimizer`, `sac_portfolio`, and `hierarchical_policy`.
- `src/position_manage/environment/` contains the trading environment, account ledger, execution adapter, and reward calculators used by position-management training.
- `src/position_manage/evaluation/` contains evaluation of position-management daily ledger records and Stage 1A risk gates.
- Experimental code is not part of the active source tree. New research should be introduced as an explicit, reviewed business module when it becomes part of the implementation plan.
- `data/` is the repository data layer. Shared loaders belong in `data/common/`, and accepted business datasets or contracts belong under `data/recall/`, `data/rank/`, or `data/position_manage/`.
- Raw-data parsing, scraping, feature generation, and embedding generation belong to `quant_etl` and must not be added under `data/recall/`.
- `src/` contains business model and training code. Do not add a `src/data/` directory.
- `api/models/` contains components reused by multiple business domains or required by a cross-project artifact contract.
- `api/losses/`, `api/layers/`, and other `api/` packages are business-neutral and must not import business packages.
- Training code lives with its owning business package. Cross-business helpers such as checkpointing and resource monitoring live in `utils/`.
- There is no shared `src/models/` directory and no business model should be added there.

## Configuration rules

`config/architecture/` contains Forge-wide settings. Business settings belong under `config/business/`. The removed `config/configs/` layout must not be recreated.

## Runtime artifacts

Datasets, checkpoints, logs, caches, ONNX files, TensorRT Engine files, and reports are runtime artifacts. Store them under ignored `output/` or `artifacts/` paths and do not commit them.
