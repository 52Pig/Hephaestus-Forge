# Script Entrypoints

Shell wrappers are the supported command-line entrypoints. Run them from any working directory.

```bash
./scripts/position_manage/train.sh
./scripts/position_manage/evaluate.sh
./scripts/inference/run.sh
```

The wrappers change to the repository root and forward all arguments to the corresponding Python entrypoint. Business logic remains under `src/`.
