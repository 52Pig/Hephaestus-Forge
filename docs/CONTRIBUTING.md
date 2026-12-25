# Contributing and handoff rules

1. Read `docs/ARCHITECTURE.md`, `docs/PROJECT_BOUNDARIES.md` and `docs/REPOSITORY_MAP.md` before changing the tree.
2. Keep business implementations in their owning `src` domain. Keep reusable components in `api` only after reuse is established.
3. Keep data loading and contracts in `data`. Keep raw data processing in `quant_etl`.
4. Keep command line entrypoints in `scripts` and tests in `tests`.
5. Keep `docs` documentation only. Do not copy source code or generated reports into it.
6. Do not add temporary, versioned or duplicate files with names such as `old`, `new`, `v2`, `fixed`, `1`, `2` or dates.
7. Before committing, inspect `git status`, run the import check, and confirm no runtime artifacts are tracked.

A handoff is complete only when the change explains the owning domain, configuration path, command entrypoint, output contract and validation command.
