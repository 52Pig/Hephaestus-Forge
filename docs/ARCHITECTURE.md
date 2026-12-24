# Forge repository architecture

The repository has six development areas and one runtime package boundary.

| Path | Responsibility |
| --- | --- |
| api/ | Public, reusable model components shared by business models |
| src/ | Business-side model, recall, rank, position management, training, evaluation, inference, and compatibility code |
| config/ | Configuration entry point and configuration files |
| docs/ | Architecture, contracts, plans, change logs, and archived historical code |
| scripts/ | Training, evaluation, deployment, scheduled-run, and shell/PowerShell entry points |
| tests/ | Unit and contract tests |
| utils/ | Shared utility classes and helper functions |

quant_etl remains the owner of raw-data ETL and Word2Vec corpus generation. Forge only consumes an accepted dataset and trains or exports models. src/data contains existing loaders and compatibility adapters, not a new ETL pipeline.

The business layer is organized as src/recall/, src/rank/, and src/position_manage/. These packages assemble network structures from src/recall/models/ and reusable components from api/models/. They own business semantics and training orchestration, while api/ stays domain-neutral.

## Rules for new code

- Put reusable neural-network building blocks in api/models/.
- Put recall and other business model implementations under src/.
- Put training entry points in scripts/ and reusable training logic in src/training/.
- Put configuration in config/ and runtime artifacts under ignored output/.
- Put tests in tests/ and project contracts or change records in docs/.
- Do not add new top-level directories without updating this document.

Historical experiments and archived source are retained under src/experiments/ and docs/archive/code/ for reference. They are not active Forge entry points.
