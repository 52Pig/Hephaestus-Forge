# Hephaestus-Forge

Hephaestus-Forge is the training and model-export project in the quant pipeline. It loads datasets accepted by `quant_etl`, trains and evaluates models, and exports ONNX and TensorRT Engine artifacts consumed by `Atropos`.

Raw-data ETL, minute-level aggregation, sector processing, corpus generation, and backtest reporting are outside this repository.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for package rules and [docs/REPOSITORY_MAP.md](docs/REPOSITORY_MAP.md) for project ownership.

Project handoff rules and the current repository map start in [AGENTS.md](AGENTS.md).

There is currently no unified model-training command. See `AGENTS.md` for the current project state and handoff rules.
