# Hephaestus-Forge

[Ranking handoff](docs/PROJECT_BOUNDARIES.md#ranking-handoff) defines read-only training inputs and local exports. The Phase 1 rank trainer is a planned interface.

Hephaestus-Forge is the training and model-export project in the quant pipeline. It loads datasets accepted by `quant_etl`, trains and evaluates models, and exports ONNX and TensorRT Engine artifacts consumed by `Atropos`.

Raw-data ETL, minute-level aggregation, sector processing, corpus generation, and backtest reporting are outside this repository.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for package rules and [docs/REPOSITORY_MAP.md](docs/REPOSITORY_MAP.md) for project ownership.

Project handoff rules and the current repository map start in [AGENTS.md](AGENTS.md).

The Word2Vec recall training entrypoint is `scripts/recall/train_word2vec.py`. See `docs/WORD2VEC_RECALL_TRAINING.md` for the input contract, output files and validation commands.
