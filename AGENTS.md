# Hephaestus-Forge Agent Handoff Guide

This file is the first stop for agents and developers joining the repository. Read these documents before changing code.

1. `docs/PROJECT_BOUNDARIES.md` for ownership boundaries between Forge, quant_etl, and Atropos.
2. `docs/ARCHITECTURE.md` for directory rules and the new-file process.
3. `docs/REPOSITORY_MAP.md` for the path-to-responsibility map.
4. The contracts and tests that cover the task at hand.

## Project purpose

Hephaestus-Forge loads accepted datasets, trains models, validates training outputs, manages checkpoints, and exports ONNX or TensorRT Engine artifacts.

- `quant_etl` owns raw data parsing, minute-level processing, sector processing, corpus generation, and dataset acceptance.
- Hephaestus-Forge owns accepted dataset loading, model training, training validation, checkpointing, and model export.
- `Atropos` owns Engine loading, production inference, candidate generation, and backtest reports.

Do not add raw market ETL, corpus generation, production inference, or backtest logic to Forge.

## Directory map

| Content | Location |
| --- | --- |
| Components shared across business domains | `api/models/` |
| Shared loss functions | `api/losses/` |
| Shared neural layers and metrics | `api/layers/`, `api/metrics/` |
| Export adapters and release contracts | `api/exporters/`, `api/contracts/` |
| Architecture configuration, when needed | `config/architecture/` |
| Business configuration | `config/recall/`, `config/rank/`, `config/position_manage/` |
| Accepted-data loaders and contracts | `data/` or an existing business data directory |
| Recall models and training | `src/recall/`, with model families in `xnet/`, `text_embedding/`, or `word2vec/` |
| Ranking models and training | `src/rank/` |
| Position-management models and training | `src/position_manage/` |
| Position environment and evaluation | `src/position_manage/environment/`, `src/position_manage/evaluation/` |
| Command-line and validation entrypoints | `scripts/` |
| Tests | `tests/` |
| Cross-domain helpers | `utils/` |
| Documentation and JSON contracts/examples | `docs/` |

Do not create `src/models/`, `src/data/`, `src/training/`, `src/experiments/`, or `src/inference/`. Training code belongs to its business domain. Move code into `api/` or `utils/` only after cross-domain reuse is established.

## Current project state

- Recall code is under `src/recall/`, with `xnet/`, `text_embedding/`, and `word2vec/` family directories.
- Ranking code is under `src/rank/`.
- Position-management models, environments, and evaluation code are under `src/position_manage/`.
- Shared accepted-data loaders and contracts are directly under `data/`.
- The supported Word2Vec recall training command is `scripts/recall/train_word2vec.py`. Do not restore the removed legacy training scripts, ETL scripts, or Atropos inference entrypoints. New training entrypoints must consume a published dataset contract and document their business domain, configuration, output paths, and validation procedure.
- Runtime output is separated by business domain and ignored by Git.

## Local output layout

For ranking, follow the [release contract](docs/PROJECT_BOUNDARIES.md#ranking-handoff). Read the configured quant_etl manifest in place. Write only to `output/rank/{model_family}/{model_version}/runs/{run_id}/` for each Phase 1 run.

| Path | Contents |
| --- | --- |
| `output/recall/` | Recall logs, checkpoints, exports, and reports |
| `output/rank/` | Ranking logs, checkpoints, exports, and reports |
| `output/position/` | Position-management logs, checkpoints, exports, and reports |
| `output/architecture/` | Framework diagnostics and architecture reports |
| `output/datasets/accepted/` | Locally available accepted datasets |

Put each run artifact under its domain directory. Keep datasets, logs, checkpoints, model binaries, reports, and caches out of Git. Add ignore rules when introducing a new runtime artifact type.

## Configuration and code rules

- `config/` contains YAML, INI, and other configuration files. Shared configuration classes currently live in `utils/config.py`.
- `config/recall/config.yaml` is recall-specific. Other business domains must use their own configuration.
- Runtime paths belong under `output/<domain>/`. Use `recall`, `rank`, `position`, or `architecture` as the output domain.
- `data/` only loads Forge-accepted data and exposes its contracts. Do not build features, repair raw data, or generate training corpora here.
- `docs/` contains documentation, JSON Schema files, and JSON examples only.
- Use descriptive filenames. Do not create `old`, `new`, `v2`, `fixed`, numeric, or date-suffixed duplicates.
- Before adding a top-level directory or shared package, confirm it is needed and update the architecture documents in the same change.

## Handoff and validation workflow

1. Run `git status --short --branch` and preserve existing user changes.
2. Read the implementation, configuration, contract, and tests for the owning domain before choosing a path.
3. Record the input contract, configuration path, command entrypoint, output path, and failure behavior.
4. Run relevant tests after changes. At minimum, compile Python sources and run the contract validation relevant to the change.
5. Check imports, old path references, `git diff --check`, and `git status`. Confirm runtime artifacts and `.venv` are not staged.
6. In the handoff, state what changed, what was verified, and any missing entrypoint or dependency.

Useful checks:

```powershell
python -m compileall -q api data src scripts tests utils
python scripts/validation/validate_rl_daily_record.py
git check-ignore -v output/recall/logs output/rank/checkpoints output/position/exports
```

The first command checks Python syntax. The second validates the sample position-management daily-record contract. Run the tests relevant to the feature being changed.
