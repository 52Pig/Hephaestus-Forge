# Script Entrypoints

Validation and position-management audit commands live under `scripts/validation/` and `scripts/position_manage/`.

```bash
python scripts/validation/audit_stage0_dataset.py --help
python scripts/validation/validate_rl_daily_record.py
python scripts/position_manage/build_stage1a_report.py --help
```

The repository currently has no supported model-training command. A training entrypoint can be added when it consumes an accepted dataset contract and records its input manifest, configuration, output artifacts, and validation results. Raw data processing remains in `quant_etl`. Production inference and backtest reporting remain in `Atropos`.
