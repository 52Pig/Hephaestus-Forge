# A 股分层强化学习文档入口

本组文档是首版开发的设计基线。实现如需改变动作定义、时间点、账户约束、奖励、Schema 或成交假设，先更新相应文档并提升版本，再改代码。

## 阅读顺序

1. [开发前规格](HIERARCHICAL_RL_PREDEVELOPMENT_SPEC.md)：首版范围、算法、环境、训练、评估、交付拆分与阶段门槛。
2. [总体实施方案](A_SHARE_HIERARCHICAL_RL_IMPLEMENTATION_PLAN.md)：Forge、Atropos、Hermes 与数据工程的职责和集成边界。
3. [逐日数据契约](rl_daily_data_contract.md)：决策、概率、订单、成交、账本和奖励的唯一审计记录。
4. [JSON Schema](../schemas/rl_daily_record.schema.json) 与[逐日样例](../examples/rl_daily_record.sample.json)：机器可读字段和账本示例。
5. [首版风险预算](../config/business/position_manage/hierarchical_rl_risk_budget.template.yaml)：10 万元账户的研究约束与验收门槛（risk budget v4）。
6. [Feature manifest 模板](../config/business/position_manage/hierarchical_rl_feature_manifest.template.yaml)：逐列固定来源、时点、单位、复权和缺失处理；当前为草案，未通过 Stage 0。
7. [推理运行预算模板](../config/business/position_manage/hierarchical_rl_runtime.template.yaml)：冻结最多 10,000 证券（5,000 候选加 5,000 当前持仓）快照的延迟、内存和超时安全行为。

8. [Atropos fee alignment](ATROPOS_FEE_ALIGNMENT.md): order-level minimum commission, partial-fill accounting, and Stage 1 acceptance tests.
9. Training seeds and checkpoint selection are frozen in the predevelopment specification and risk-budget template.
10. The predevelopment specification defines non-overlapping OOS scoring blocks and the unique-date bootstrap series.
11. [Stage 0 audit report template](STAGE0_DATA_AUDIT_REPORT_TEMPLATE.md): required data, timing, and execution sign-off fields.
12. [Current Stage 0 data audit](STAGE0_DATA_AUDIT_REPORT.md): measured coverage and blockers; current status is BLOCKED and is not a data sign-off.
13. [Stage 1A baseline/capacity report template](STAGE1A_BASELINE_AND_CAPACITY_REPORT_TEMPLATE.md): matched rule baselines, target-gap fill ratio, and go/no-go outcome before PPO.
14. [Implementation status](IMPLEMENTATION_STATUS.md): delivered prototype components, their boundaries, and remaining hard gates.
15. [Stage 1A baseline implementation](STAGE1A_BASELINE_IMPLEMENTATION.md): record-based metrics, target-gap attribution, score blocks, rolling windows, and report command.
16. [Stage 1A report manifest schema](../schemas/stage1a_report_manifest.schema.json), [validation baseline freeze schema](../schemas/stage1a_validation_selection.schema.json), [execution replay audit schema](../schemas/stage1a_execution_audit.schema.json), [capacity attribution schema](../schemas/stage1a_capacity_attribution.schema.json), and [blocked manifest template](../examples/stage1a_manifest.template.json).
15. [Stage 0 增量盘点附录](STAGE0_DATA_AUDIT_ADDENDUM_20261108.md)：2026-11-08 只读库存结果；明确仍为 BLOCKED，不是审计签字。
16. [实盘账户状态接入决策](LIVE_ACCOUNT_STATE_ACCESS_DECISION.md)：当前开户券商未提供授权账户查询/交易接口；在获得授权并完成对账前仅允许影子运行或人工确认执行。
17. [Hermes 人工账户快照运行手册](../../Hermes/docs/MANUAL_ACCOUNT_SNAPSHOT_RUNBOOK.md)：线上人工录入账户状态、生成订单建议、人工确认下单和收盘后成交回填流程。
18. [Stage 0 日线全量结构审计附录](STAGE0_DATA_AUDIT_ADDENDUM_20261109.md)：8.63M 行日线检查、逐文件内容哈希和坏行情隔离机制；Stage 0 仍为 BLOCKED。
19. [PIT 元数据全量适配清单](../artifacts/outputs/pit_metadata_inventory_20261109.json)：1,080 个历史快照的哈希、有效行和行业缺失隔离统计。
20. [双分钟源抽样证据](../artifacts/outputs/stage0_dataset_inventory_20261109.json)：固定日期×证券网格的分钟条数、首分钟边界、成交量倍率和日线成交额对账。

## 冻结的首版假设

初始资金为人民币 100,000 元。离线研究样本外最大回撤门槛暂定 15%，预警为 10%，12% 启动降风险，成本/容量压力场景的最大回撤上限为 20%；这些是风险预算和晋级阈值，不是对实际回撤的保证，也不是未来实盘风险参数。设置依据与限制见开发前规格和风险预算模板。其余风险限额、CSI All Share 基准、成本压力场景、候选筛选规则、低层动作分布、奖励和验收条件均在上述规格或配置中定义。所有比例按小数记录，例如 0.15 表示 15%。

首版只做离线训练、Atropos 对齐回测和 Hermes 影子/人工确认运行；该规格不授权实盘下单。训练/验证/最终测试日期、逐字段数据覆盖结论及最终撮合参数必须先经数据审计登记。风险预算中的空日期和空实盘字段是明确的发布门槛，不是算法接口待定项。

## 开工顺序

阶段 0 数据与风险配置审计 → 阶段 1 账本/执行环境和 Atropos 对账 → 无 RL 的策略可行性闸门 → 阶段 2 高层验证 → 阶段 3 低层验证 → 阶段 4 联合训练与扩池 → 阶段 5 Hermes 影子运行。无 RL 闸门失败即停止，不投入 PPO 训练；每一阶段的输入、产物、量化门槛和失败回退规则以开发前规格为准。

# 最新实现契约

- [公司行动事件契约](CORPORATE_ACTION_EVENT_CONTRACT.md)
- [实现状态](IMPLEMENTATION_STATUS.md)



### Latest Stage 0 evidence

- [2026-11-13 legacy limit-cache audit addendum](STAGE0_DATA_AUDIT_ADDENDUM_20261113.md): explains why the old `_limit.npy` feature cache is not an execution-status source.
- [Machine-readable cache audit](../artifacts/outputs/legacy_limit_cache_audit_20261113.json).
- [Machine-readable local status-source candidate inventory](../artifacts/outputs/local_status_candidate_inventory_20261113.json).


