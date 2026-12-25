# Word2Vec recall training

## Ownership

`quant_etl` owns point-in-time parsing, minute-level processing, sector mapping, daily sentence generation and dataset acceptance. Forge only loads the published corpus and manifest, trains the recall model, validates artifacts and exports the stock vectors. Atropos loads the released stock vectors and applies the recall strategy.

## Input contract

The default input is `D:/tool/pycharm_workspace/quant_etl/output/word2vec_dataset/2000_2025`. It must contain `word2vec_corpus.txt` and `manifest.json`. The corpus accepts the quant_etl space-separated format, with one stock sequence per line. The loader also accepts the tab-separated date/sector format for compatibility, but Forge does not rebuild or reorder sequences.

The command requires `acceptance_status=accepted` in the manifest. The current local dataset predates that field, so the completed local run used `--allow-unaccepted`. That override is recorded in `release_manifest.json` and must be removed for a release after quant_etl publishes an accepted manifest.

## Implementation

The model is Skip-gram with negative sampling implemented with the repository's PyTorch dependency. Input embeddings are trained from stock co-occurrence windows. The exported stock vector is the normalized input embedding, keyed by the stock code.

Run from the repository root with:

```powershell
python scripts/recall/train_word2vec.py --dataset-dir D:/tool/pycharm_workspace/quant_etl/output/word2vec_dataset/2000_2025 --output-dir output/recall/word2vec
```

For the current unmarked local dataset only:

```powershell
python scripts/recall/train_word2vec.py --allow-unaccepted
```

## Outputs

All runtime artifacts stay under `output/recall/word2vec/` and are ignored by Git.

| File | Purpose |
| --- | --- |
| `stock_vectors.tsv` | Atropos-compatible text vectors. First line is vocabulary size and dimension, followed by `stock\tvector` rows. |
| `stock_vectors.npy` | Row-major normalized vectors. Use `vocabulary.json` for row keys. |
| `vocabulary.json` | Row order for the NumPy matrix. |
| `checkpoint.pt` | Forge training checkpoint. |
| `checkpoints/checkpoint_step_*.pt` | Periodic recovery checkpoints containing model, optimizer, epoch and global step. The default interval is 1,000 training steps. |
| `release_manifest.json` | Dataset fingerprint, parameters, training history and artifact format. |
| `training.log` | Timestamped startup, per-epoch loss, validation and failure traceback log. |

Atropos should consume `stock_vectors.tsv` together with `release_manifest.json`. Forge does not add production inference or candidate generation.

## Validation

```powershell
python -m pytest -q tests/test_word2vec_trainer.py
python -m compileall -q src/recall/word2vec scripts/recall
```

Before release, verify that the TSV header dimension matches every row, the vocabulary size matches `vocabulary.json`, and the dataset fingerprint in the release manifest matches the source corpus.

During training, the command logs the loaded sentence, token, vocabulary and pair counts, records one loss value per epoch, rejects non-finite loss values, and validates the NumPy, TSV and vocabulary dimensions before reporting success. Any exception is written with a traceback to `training.log` and the command exits with a non-zero status.

## Intrinsic evaluation

Run the evaluation after training with:

```powershell
python scripts/recall/evaluate_word2vec.py --model-dir output/recall/word2vec --dataset-dir D:/tool/pycharm_workspace/quant_etl/output/word2vec_dataset/2000_2025
```

The command writes `evaluation_report.json` and `nearest_neighbors.tsv` under the model directory. It measures stock coverage, vector norms, positive co-occurrence cosine, random-negative cosine, MRR, and Recall@1/5/10. These are in-sample intrinsic checks because the vectors were trained from the same corpus. Atropos still needs a separate out-of-sample recall evaluation against its registered labels and capacity protocol.
