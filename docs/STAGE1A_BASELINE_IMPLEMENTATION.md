# Stage 1A 基线统计实现

`evaluation/baseline_metrics.py` 只接受已经通过逐日契约校验的记录，按交易日排序后计算净值路径、年化净 CAGR、峰值回撤、年化波动、Sharpe、主动订单负荷、实际成交换手、T+1/涨跌停阻塞量和目标缺口成交率。

成交率只使用记录中明确提供的 `eligible_target_gap_notional` 与 `matched_filled_notional`。缺少任一字段时不补零，`fill_ratio` 为 `null`，Stage 1A 状态为 `INCOMPLETE`。该模块不读取未来价格、不重建成交、不把未成交订单当作成交。

`check_stage1a_gates()` 输出每一项通过状态，默认门槛来自当前风险预算模板；正式报告仍需按场景分别传入基准、成本压力、容量压力和组合严重压力参数。没有完整 PIT 数据和 Forge/Atropos 逐订单回放前，不得把统计结果解释为策略有效性或启动 PPO。

## 报告生成器

使用 `python scripts/build_stage1a_report.py <manifest.json> --output <report.json>`。Manifest 结构由 `schemas/stage1a_report_manifest.schema.json` 固定；日记录仍须先通过 Schema 2.6.0 语义校验，风险预算、特征清单、数据快照、证券池、OOS 日历及审计报告都须与 SHA-256 对上。只有 Stage 0、Forge/Atropos 回放证明和样本外未查看声明均指向同一冻结数据与协议，报告才可能达到 `PASS`。

每种场景均提交 Top-50、待评策略和在验证期选出的冻结规则基线三套同日期 JSONL。四种场景固定为：基础（2% ADV、实际成本）、成本压力（2% ADV、佣金 1.5 倍、税费不变、滑点 1.5 倍）、容量压力（1% ADV、基础成本）、组合严重压力（1% ADV、税费/佣金不变、滑点 2 倍）。逐记录执行模型、费用版本和 ADV 上限必须与声明相同；每个场景另附带哈希的 Forge/Atropos 成交对账审计，绑定场景倍率、数据/日历哈希、两边提交版本和比较记录数。

成交容量旁表为 JSONL，每行对应一个原始目标缺口，遵守 `schemas/stage1a_capacity_attribution.schema.json`。`target_gap_id` 必须等于 `origin_decision_id|symbol|side|signed_target_gap_shares_at_origin`；可成交缺口分母按原始未复权参考价计算。每一笔匹配成交用 `fill_key` 唯一引用日记录中的订单/证券/方向/数量/成交价/时间组合，按原始参考价重算匹配金额。一个成交只能归属一个缺口；缺口原始股数、金额、成交股数/金额和订单生命周期都要对上。若同一日记录中有不可区分的完全相同成交，工具拒绝归因，须先在生产记录中增加稳定成交 ID。

报告输出唯一日期拼接总计、逐个不重叠 63 日评分块，以及步长 63 日的重叠 252 日稳定性窗口。每个 252 日窗口的缺口成交率只计算该窗口内起始的缺口和窗口内发生的已匹配成交，避免把窗口外成交回填成窗口内成功。基准场景执行 20 日移动区块配对 bootstrap，10,000 次、种子 20261025。验证期选出的规则基线需有单独冻结清单，列出验证期结束日、候选排除信息、预注册规则集合和冻结时间。少于 63 个唯一样本日、日期不齐、缺任一场景、验证规则选择时间晚于 OOS 开始、来源哈希错误或缺审计签字时均返回 `INCOMPLETE`；数据完整但闸门失败返回 `FAIL`。

当前提供的 `examples/stage1a_manifest.template.json` 刻意保留 `BLOCKED` 状态和占位文件，运行生成器会得到 `INCOMPLETE`。这是预期结果；它不是正式结果，也不提供启动 PPO 的许可。
