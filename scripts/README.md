# Script Entrypoints

The [ranking handoff](../docs/PROJECT_BOUNDARIES.md#ranking-handoff) defines the planned training and export layout under `output/rank/{model_family}/{model_version}/runs/{run_id}/`. The recall commands below do not train the Phase 1 ranker.

Validation and position-management audit commands live under `scripts/validation/` and `scripts/position_manage/`.

```bash
python scripts/validation/audit_stage0_dataset.py --help
python scripts/validation/validate_rl_daily_record.py
python scripts/position_manage/build_stage1a_report.py --help
```

The supported recall training entrypoint is `scripts/recall/train_word2vec.py`. It consumes the Word2Vec corpus and manifest published by `quant_etl`, writes artifacts under `output/recall/word2vec/`, and records the data fingerprint in `release_manifest.json`. Raw data processing remains in `quant_etl`. Production inference and backtest reporting remain in `Atropos`.

Run the intrinsic vector evaluation with `python scripts/recall/evaluate_word2vec.py`. It writes the report and nearest-neighbor samples under `output/recall/word2vec/`.
