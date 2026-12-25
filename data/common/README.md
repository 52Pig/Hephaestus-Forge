# Data boundary

This directory contains existing data-loading contracts and legacy compatibility adapters used by older model domains.

New data processing for the Word2Vec project belongs to `quant_etl`. Forge must not parse raw minute-level files, build sector membership histories, aggregate daily sentences, or regenerate the training corpus. New Forge code may only load an accepted dataset and its manifest for training and validation.

Runtime datasets and caches stay outside Git under local `output/` or `artifacts/` directories.
