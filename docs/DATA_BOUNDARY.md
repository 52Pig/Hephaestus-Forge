# Data boundary

The `data/` package contains shared loaders, point-in-time contracts, market-data validation, and runtime dataset adapters used by active Forge entrypoints.

New data processing for the Word2Vec project belongs to `quant_etl`. Forge must not parse raw minute-level files, build sector membership histories, aggregate daily sentences, or regenerate the training corpus. New Forge code may only load an accepted dataset and its manifest for training and validation.

Runtime datasets, raw files, processed files, metadata snapshots, and caches stay outside Git under local `output/` or `artifacts/` directories. The `data/` package must contain source code and contracts only.
