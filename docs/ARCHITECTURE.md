# Hephaestus-Forge 架构规范

## 项目职责

Hephaestus-Forge 只负责加载已经验收的数据集、训练模型、验证训练结果、保存 checkpoint，以及导出 ONNX 和 TensorRT Engine。

原始行情解析、分钟数据加工、申万行业处理、训练语料生成和数据集验收由 `quant_etl` 负责。Engine 加载、线上推理、候选生成和回测报告由 `Atropos` 负责。

## 顶层目录

```text
api/        跨业务复用的模型组件、损失、层、指标、契约和导出适配器
config/     架构配置和业务配置
data/       已验收数据的加载器、数据契约和业务数据接口
src/        业务模型与训练实现
scripts/    受支持的命令行入口和运维校验脚本
tests/      单元测试、集成测试和契约测试
utils/      跨业务工具
docs/       文档、契约说明、JSON Schema 和示例
```

仓库根目录不放业务 Python 文件。新运行产物只写本地 `output/`。历史 `artifacts/` 仍由 Git 忽略。

## 文件归属规则

### `api/`

只放至少被两个业务域复用，或属于模型导出契约的代码。公共模型放在 `api/models/`，公共损失放在 `api/losses/`，公共网络层放在 `api/layers/`，指标放在 `api/metrics/`，数据和发布契约放在 `api/contracts/`，导出适配器放在 `api/exporters/`，运行时辅助放在 `api/runtime/`。

`api/` 不得依赖 `src/recall`、`src/rank` 或 `src/position_manage`。

### `src/`

只放业务模型和训练代码。

- `src/recall/` 放召回模型和召回训练。不同模型族可以建立直接子目录，例如 `xnet/`、`text_embedding/`、`word2vec/`。
- `src/rank/` 放排序模型和排序训练。模型文件直接放在该目录下，新增多个模型时用清晰的模型文件名区分。
- `src/position_manage/` 放仓位和组合模型、训练、环境及训练评估。环境放在 `environment/`，训练结果评估放在 `evaluation/`。

不创建 `src/models/`、`src/data/`、`src/training/`、`src/experiments/`、`src/inference/`。推理属于 Atropos，训练代码随业务域归属。

### `data/`

The shared accepted-data loaders and contracts live directly under `data/`. Add `data/<domain>/` only when a business domain needs multiple data modules. Do not create empty grouping directories or raw, processed, or cache trees.

### `config/`

架构级配置直接放在 `config/architecture/`。业务配置按 `config/recall/`、`config/rank/`、`config/position_manage/` 归类。不得创建 `config/configs/`，不得在业务目录堆放带日期的临时副本。

### `scripts/`

`scripts/position_manage/` contains position-management audit and report tools. Recall training entrypoints belong under `scripts/recall/`, with model implementations under the matching `src/recall/<model-family>/` directory.

脚本不得承担 quant_etl 的数据加工，也不得承担 Atropos 的线上推理和回测。

### `docs/`

`docs/` 只放 Markdown、JSON Schema、JSON 示例和架构图等文档材料。这里不能放 Python、Shell、配置、日志、数据集、模型文件、缓存或实验输出。代码变更记录写在 Git 提交信息中，不在 `docs/` 复制代码。

## 新增文件流程

1. 先判断文件所属职责和输入输出。
2. 优先放入现有业务目录，禁止为了单个文件增加同义的中间层目录。
3. 只有跨业务复用已经明确时才放入 `api/` 或 `utils/`。
4. 运行入口放 `scripts/`，测试放 `tests/`，说明放 `docs/`。
5. 新增配置必须说明是架构配置还是业务配置，并放入对应目录。
6. 新增文件前检查是否已有同职责实现，避免创建 `*_old`、`*_new`、`*_v2`、`*_fixed` 和日期副本。
7. 提交前执行目录检查、导入检查和测试。运行产物、缓存、虚拟环境和本地配置不得进入 Git。

## 交接要求

每个可交付模块都必须说明所属业务域、输入数据契约、配置入口、命令行入口、输出工件和验证命令。文件名应能表达模型或职责，避免使用 `1`、`2`、`new`、`temp` 等无语义后缀。

## Local output layout

Training files are separated by business domain under `output/recall/`, `output/rank/`, and `output/position/`. Framework diagnostics use `output/architecture/`. Existing local datasets may use `output/datasets/accepted/`. [Phase 1 ranking](PROJECT_BOUNDARIES.md#ranking-handoff) reads the accepted quant_etl manifest in place and writes logs, checkpoints, exports and reports to `output/rank/{model_family}/{model_version}/runs/{run_id}/`. Git ignores the entire output tree.
