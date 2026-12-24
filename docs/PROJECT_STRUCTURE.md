# 离线模型研发与训练架构规范

## 目标

本项目不按网络名称、实验编号或版本号复制目录。模型结构由组件组合，训练差异用配置表达，业务差异留在所属业务域。每个模块有稳定输入输出、单一职责和清楚的依赖方向，运行产物能追溯到数据、配置、代码和环境。

没有一套适合所有任务的“最佳框架”。规范借鉴成熟训练系统的职责边界：PyTorch 的模块组合与 state_dict 契约、Lightning 对数据模块和训练控制的分离、Transformers Auto 类的配置驱动构造，以及 MLflow/W&B 的运行和产物追踪。本项目优先保持原生 PyTorch；外部平台通过适配层接入，公共模型组件不依赖平台。

参考资料：

- PyTorch 模块与序列化：https://pytorch.org/docs/stable/generated/torch.nn.Module.html 和 https://pytorch.org/docs/stable/notes/serialization.html
- Lightning DataModule：https://lightning.ai/docs/pytorch/stable/data/datamodule.html
- Transformers Auto Classes：https://huggingface.co/docs/transformers/en/model_doc/auto
- MLflow Tracking：https://mlflow.org/docs/latest/ml/tracking/

## 当前仓库边界

当前顶层结构保持少量稳定代码域；运行数据统一进入 artifacts/，历史实验代码统一进入 experiments/legacy/ 或 experiments/incubate/：

```text
Hephaestus-Forge/
├─ data/                           # 数据契约、加载与 sources 外部数据适配
├─ models/ training/               # 模型组件、训练器与目标函数
├─ recall/                         # 召回模型方向
├─ ranking/                        # 排序模型方向（Top10）
├─ position_management/            # 持仓量管理模型方向
├─ evaluation/ inference/          # 评估与推理
├─ experiments/                    # 当前实验、legacy、incubate
├─ docs/ tests/ configs/            # 文档、测试与配置
├─ artifacts/                      # checkpoints、logs、outputs、inference_results
└─ archive/                        # 已冻结历史归档
```

| 位置 | 长期职责 |
|---|---|
| config.py、configs/ | 配置入口。旧 conf 内容已归档到 configs/legacy/，新实验配置直接放 configs/。 |
| data/sources/ | 外部数据源适配和原始快照获取；保留来源、事件时间、可用时间与版本。 |
| data/、schemas/ | 数据读取、领域数据契约和格式校验；不放模型或训练循环。大体量原始数据和缓存不进入源码版本管理。 |
| models/ | 根业务模型、公共模型组件与模型构造注册表。XNet 等架构作为模块文件，不另建单网络顶层目录。 |
| models/components/ | 不带业务语义的 PyTorch 积木，供不同网络组合；只依赖张量和 PyTorch。 |
| training/ | 根业务训练器、通用目标函数、训练状态和 checkpoint 能力。历史训练入口暂时兼容，重复逻辑逐步迁移。 |
| evaluation/ | 只读评估指标、验证方案与分段稳定性分析；不更新模型参数。 |
| position_management/ | 持仓状态、仓位决策、组合约束和执行适配；本项目不提供独立回测业务。 |
| inference/ | 加载验证过的模型和对应预处理状态，按发布契约执行预测。 |
| experiments/ | 研究和实验入口。按功能命名文件，不按模型架构建目录。 |
| recall/ | 召回业务域。只保留已验证或正在验证的候选生成实现；无效探索代码应删除或归档，不作为正式模型入口。 |
| tests/ | 根级契约、数值、边界与兼容性测试。 |
| docs/ | 项目架构和操作说明。研究记录放已有 docs/experiments/，不散落到代码根目录。 |
| artifacts/ | 所有本地权重、日志、推理结果和实验输出。新运行写入 artifacts/outputs/<业务域>/<run_id>/；不承载可复用源码。 |

仓库仍保留多个版本化训练脚本。迁移采用“新代码走规范、旧入口渐进转接”，不为追求目录整齐而一次性移动仍被脚本引用的数据、checkpoint 或训练文件。

## 端到端离线训练流程

数据快照与契约 → 时间切分 → 特征拟合和变换 → DataModule → Model Registry → Objective → Trainer → Evaluator → Backtest 和发布门禁 → Run Artifact → Inference。

### 数据与特征

- 数据适配器输出有来源和版本的数据快照，区分事件发生时间与数据实际可用时间。
- 数据契约验证字段、类型、重复、缺失、标签范围和时间覆盖。金融时间序列按交易时间进行 walk-forward 或固定时间切分，禁止随机拆分带来未来信息泄漏。
- FeaturePipeline 只用训练切片拟合归一化统计、类别词表、缺失策略和降维状态。验证、测试与推理加载同一份拟合状态，只执行 transform。
- 缓存键包含数据快照、切分边界、特征定义、预处理状态版本和序列化格式。DataModule 负责 Dataset、采样、collate、mask 与 DataLoader，不把数据文件读取逻辑塞入模型或训练循环。
- 每个 batch 的字段、shape、dtype、时间可用性和 padding 约定必须可检查。跨业务域的统一只统一传输契约，不抹去领域语义。

### 模型和公共组件

- models/components/ 保存纯网络积木，如 MLP、embedding adapter 和序列编码器。公共组件以明确的构造参数和张量形状组成，不读文件、不访问数据服务、不创建优化器。
- 业务域模型留在对应包内组合公共积木；未验证的历史模型不得以正式业务包形式长期保留。
- models/registry.py 以稳定模型标识映射构造函数。配置提供模型标识和结构参数；自定义网络可注册构造函数，不复制训练或推理管线。
- ModelScope 等外部平台若需要自定义模型，通过独立适配器将平台配置映射到本地模型构造和权重契约。公共组件不导入平台 SDK。
- 只有语义一致且确实被多个模型复用时才抽成公共组件。mask 语义、归一化、时间信息或输出契约不同就保留领域实现。

### 目标函数与损失

- training/objectives/ 是通用监督学习目标函数的唯一实现位置。Objective Registry 用配置名称构建目标函数；新增算法通过注册构造器接入，不在每个模型文件或训练脚本里重写公式。
- 当前注册项覆盖 MSE、MAE、BCE、BCEWithLogits、Huber、SmoothL1，以及 ListNet、RankNet、ApproxNDCG、NeuralNDCG、ListMLE 等排序损失。
- MultiTaskObjective 将每个任务的 criterion、任务权重、样本权重和有效 mask 汇总；每个任务仍使用匹配的预测形式与标签语义。二分类 logits 应选 BCEWithLogits；概率输出才选 BCE。
- pointwise 目标保留逐样本 loss，再统一应用 mask 和 sample weights。listwise、pairwise 等分组目标保留各自需要的 group 上下文；不把样本级加权机制强加给组级公式。
- 日期分组 GRPO 使用根级 training/objectives/policy.py，业务参数由调用方显式传入。
- 抽象目标是稳定注册接口、输入输出契约、指标分项与配置，不是让所有损失继承一个大基类。

### 训练控制、评估和产物

- Trainer 负责优化器、学习率调度、混合精度、梯度裁剪、梯度累积、恢复、早停和训练事件；不藏入标签解释、目标公式和交易约束。
- Evaluator 在固定验证/测试切分上运行只读预测，报告总体和时间切片指标、样本覆盖、非有限值与置信区间。测试切片不参与调参、早停或 checkpoint 选择。
- Backtest 接收当时可用的信号、行情、交易限制与执行模型，明确费用、滑点、成交与容量假设。以投资组合净表现和风险门槛验收策略。
- ArtifactStore 以唯一 run_id 写入配置、数据与特征引用、代码提交、环境、随机种子、启动参数、指标、日志和权重。使用原子写入，明确 checkpoint schema；支持恢复时保存优化器、调度器、训练步数及随机数生成器状态。
- 推理发布只消费通过评估和回测门禁的完整产物，连同模型 schema、预处理状态和特征契约一起发布。

## 已落地能力与待迁移部分

已落地并开始被调用的抽象：

- models/components/ 提供共享 MLP、文本适配器和序列编码器；models/registry.py 支持按稳定名称构建 MLP、XNet 和后续注册的自定义网络。
- training/objectives/ 集中管理点级与排序目标，提供配置注册、MultiTaskObjective、任务权重、mask 和样本权重。主预测模型复用统一的目标组合，v13 ListNet 和 v11 pairwise 训练入口使用共享排序目标。
- Top10 的日期分组 GRPO 已合并到根级 training/objectives/policy.py，保留随机截断与全日头部加权的参数差异和旧兼容导入。
- Top10 v6/v7 复用共同的逐周期注意力层，并保留模型参数键和已有 checkpoint 加载行为。
- 仓库已有 training/checkpointing.py 的原子 checkpoint 和随机状态记录能力；它不是所有训练任务已经统一使用的运行产物服务。

尚未统一的部分属于后续迁移目标，不应误认为当前已全部实现：

- 各业务域仍有不同 Dataset、特征处理和训练入口；通用 FeaturePipeline 与 DataModule 尚未形成唯一接口。
- 根业务与 Top10 的 Trainer、Evaluator 和 Backtest 尚未收敛为可复用端到端流水线；当前历史脚本仍需逐项验证。
- outputs/<业务域>/<run_id>/ 完整 manifest 与跨训练任务统一的 ArtifactStore 仍需逐步接入。
- 迁移顺序按真实重复和调用点执行；每次比较数据切分、batch、目标函数、梯度更新、指标和 checkpoint，避免只移动文件而改变训练行为。

## 目录和命名规则

### 公共组件边界

`models/components/` 是唯一的通用网络组件层：

- `mlp.py`：MLP 与基础前馈块。
- `attention.py`：TransformerBlock、TransformerEncoder、DINAttention。
- `sequence.py`：GRU 等序列编码器。
- `embeddings.py`：文本和离散特征 embedding 适配器。

`training/objectives/` 是唯一的训练目标层，集中维护 pointwise、pairwise、listwise、multitask 和 policy 目标。业务目录只组合这些组件，不复制实现。

### 命名规则

- 目录按稳定职责命名：`recall`、`ranking`、`position_management`、`models`、`training`、`data`。
- 文件按职责命名：`transformer.py`、`din.py`、`mlp.py`，不使用 `v1`、`v2`、`final`、`new` 作为长期目录或公共组件名称。
- 同一结构的超参数差异放入配置和 registry；只有输入输出契约或业务语义发生实质变化时才新增实现。
- 运行产物、checkpoint、缓存和导出文件只能写入 `artifacts/`。

- 同一架构的宽度、dropout、特征选择和训练超参改为配置项，不新增 model_v2.py、model_final.py 或按网络名建目录。
- 结构或业务语义发生实质变化、必须并行评估时，允许保留多个实现文件；共享相同计算层并记录模型/特征 schema 版本。
- 实验入口按任务功能命名，结果写到运行产物区。源码旁不生成日志、权重、CSV 报告或临时副本。
- 文档按用途进入 docs/ 已有子目录。项目架构规范只维护本文件，实验结论和一次性诊断不另生成根目录架构文档。
- 不创建只有转发逻辑、空包或未来设想接口的目录。先有真实用例和稳定契约，再提升为公共模块。

## checkpoint 和迁移兼容

checkpoint 契约包含参数键、形状、模型 schema、特征顺序、预处理状态和标签定义。移动模块时保留模型成员名称；更改结构或特征时显式提高 schema 并提供权重迁移，无法迁移则清晰拒绝加载。旧导入路径可以暂时转发到新实现，但新增能力只在唯一规范模块维护。

迁移次序：

1. 公共模型组件、模型注册与目标函数进入稳定模块，新实验直接复用。
2. 历史模型入口保留旧导入和 state_dict 键；每次抽取都验证参数布局、梯度和已有 checkpoint 加载。
3. 从重复训练脚本逐项抽取数据模块、目标函数、训练循环和产物记录；对照输入、采样、loss、更新次数及验证指标。
4. 新旧实现完成时间切分验证、回测成本检查和发布清单检查后，才迁移历史运行。未经核对不搬动活跃数据和权重。
