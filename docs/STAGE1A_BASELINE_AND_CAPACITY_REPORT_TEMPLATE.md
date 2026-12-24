# Stage 1A 无 RL 基线与容量报告

本模板用于记录 PPO 开始前的无 RL 可行性闸门。所有区间、候选、成本、成交窗口和风险门槛必须在打开对应 OOS 评分块前冻结。报告缺少字段或成交账本无法逐日核对时，结论为 `FAIL/INCOMPLETE`，不得启动 PPO。

## 实验身份

| 字段 | 值 |
|---|---|
| protocol_id / report_version | |
| risk_budget_version | `a_share_hierarchical_rl_100k_v4` |
| risk_budget_config SHA-256 | |
| feature_manifest_version / hash | |
| data_snapshot / universe / calendar hashes | |
| Forge commit / Atropos commit | |
| execution model / fee schedule / slippage model versions | |
| PIT data audit status / approval reference | |
| candidate generator rule / code hash | |
| direction-signal model or rule ID / artifact hash | |
| pool-to-direction rule, target count, and score tie-break | |
| train / validation / OOS score periods | |
| 63-session OOS blocks / unique OOS session count | |
| strategy candidate and frozen parameter hash | |
| validation-selected rule baseline and freeze timestamp | |

## 候选覆盖与排序信号冻结

按交易日附表报告候选生成器：PIT 合格股票数、实际候选数、全市场留存比例、候选池相对上一交易日重合率、板块/行业覆盖及未知行业数、当前持仓并集保留率、按原因拆分的排除数量、高层是否更新及生效方向池来源决策 ID/哈希。非更新日须验证方向池按原决策延续；新候选不得提前进入低层，候选出榜也不自动触发退出。该表用于识别候选池随时间的覆盖变化，不把事后收益标签转成“召回率”。若阶段使用现有排序信号，必须先登记并冻结其模型/规则 ID、artifact SHA-256、训练截止日、输入 feature manifest、分数方向、阈值/Top-N、并列规则，以及每期输入/输出快照哈希。候选池外的持仓仍必须保留在高层动作集合中。

## 固定比较方案

唯一日期拼接 OOS 必须作为连续账户回放：每个策略在首个评分日以 100,000 元初始化一次，跨连续 63-session 评分块保留资金、持仓、可卖数量、未完成订单及风险状态，不得逐块重置。边界切换模型/规则时，依新版本重算高层方向和目标，并按订单生命周期规则处理旧单；不得丢弃历史成交或费用。

每个策略必须使用同一批 point-in-time 日期与证券池、初始 NAV CNY 100,000、80% 总仓上限、8% 单票上限、20% `active_turnover` 订单负荷上限、T+1、同一成交窗口/费用/滑点。基准场景单票参与率上限为原始成交额 `ADV20` 的 2%。成本压力使用佣金 1.5 倍、税费不变、滑点 1.5 倍；容量压力使用 1% ADV 和基准成本；组合严重压力使用 1% ADV 与滑点 2 倍。每种场景都单独报告，禁止把某一压力结果代替全部压力。比较至少包括：

1. 固定 Top-50 等权，80% 总暴露（唯一固定主基线）。
2. 当前无 RL 候选信号 + 规则低层。
3. point-in-time 低波 + 流动性过滤规则，按本方案限制重新运行。
4. 固定方向 + 波动率/风险预算规则低层。
5. CSI All Share 总回报基准。

最佳规则基线仅可由每个 OOS origin 对应的 252-session validation 期选出，标准为通过该配置所有验证风险门槛的方案中净 CAGR 最高者；并列依次按较低 MDD、较低实际 `filled_turnover`、稳定的策略 ID 排序。候选策略本身不得进入基线选择。若没有规则基线通过验证硬风险门槛，则该 origin 标记失败，不得退回一个较弱基线并继续。

## 容量/成交缺口口径

`active_turnover` 是执行前保守的订单负荷快照：当日新报订单按全量计入，跨日订单按当日开始时的剩余股数计入，按点时参考价累计买卖两侧名义金额后除以 `nav_before`。当日成交、撤单或拒单不追溯冲减快照；它不是实际成交换手。`submitted_turnover` 另报当日新报量，`filled_turnover` 另报实际成交量。逐日总订单负荷必须不超过 20%，单票 gross ADV 参与率不得超过对应场景限额。

对每个决策日，按通过投资组合、现金、单票/行业权重、整手和 T+1 等硬约束后的目标股数差额计算 `eligible_target_gap_notional`，但在 ADV 与 active-turnover 限制裁剪之前计算。随后排除停牌、涨跌停无法成交等已确认制度性阻塞；这些金额须独立报告。记录契约没有单独的 `target_gap_id` 字段时，报告分析账本必须生成稳定映射：`target_gap_id = origin_decision_id | symbol | side | signed_target_gap_shares_at_origin`；对该目标缺口内的成交，按实际成交股数乘以同一原始 point-in-time reference price 计算 matched notional，不能用成交价变动改变填单比例。以首次出现的稳定 `order_id` 追踪订单来源；历史携带订单保留原始缺口归属，目标替换后未完成部分记为 `superseded` 并关闭，不能转嫁到新缺口或重复计数。映射表作为审计附件保存。报告：

- `fill_ratio = matched_filled_notional / eligible_target_gap_notional`，分别汇总全样本、买/卖、股票类别和每个 252-session window。
- 尚未成交、撤单、拒单、ADV/换手裁切和目标被新决策替代的金额分项列出；不得从分母或订单流中静默删除。
- 基准全样本成交率至少 95%；1% ADV 容量压力下至少 90%。这是本研究的执行可行性门槛，不是从旧回测拒单率直接推算出的历史事实。另报告窗口分布和最差窗口，不允许只报全期加权均值掩盖局部容量失效。
- `active_turnover` 按本契约定义的执行前订单负荷快照计算；ADV 参与率以决策时点前 20 个交易日原始成交额均值计算。若任一 required ADV 输入缺失/状态不明，该股票当日不得新开仓。

## 结果表

每行对应一个策略 × 一个 OOS 评分块 × 一个场景，并另附唯一日期拼接总计：

| Strategy | OOS block | Scenario | Net CAGR | Sharpe | Ann. vol | Max DD | Relative CAGR vs Top-50 | Relative CAGR vs selected rule | DD gap vs selected rule | Fill ratio | Active order load | Submitted turnover | Filled turnover | Mean/peak gross exposure | Costs | T+1/limit blocked | Unfilled/deferred |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| | | | | | | | | | | | | | | | | | |

## 各场景的通过门槛

| Scenario | Net CAGR | Sharpe | Max DD | Annualized vol | Target-gap fill ratio | Relative CAGR vs Top-50 |
|---|---:|---:|---:|---:|---:|---:|
| Base: 2% ADV, actual costs | > 0; gain ≥ 2 pp | ≥ 0.60 | ≤ 15% | ≤ 15% | ≥ 95% | ≥ 2 pp |
| Cost stress: 2% ADV, 1.5x commission and slippage | > 0 | ≥ 0.50 | ≤ 20% | ≤ 15% | ≥ 95% | > 0 |
| Capacity stress: 1% ADV, base costs | > 0 | ≥ 0.50 | ≤ 20% | ≤ 15% | ≥ 90% | > 0 |
| Combined severe: 1% ADV, 2x slippage | > 0 | ≥ 0.50 | ≤ 20% | ≤ 15% | ≥ 90% | > 0 |

All scenarios must pass their row. The paired bootstrap lower confidence bound above zero is required for the base comparison; bootstrap samples must not mix scenario returns. A `FAIL` in any required scenario blocks progression to PPO.

另附 unique-date paired block bootstrap：策略与 Top-50 主基线每日简单净收益配对；20-session paired blocks、10,000 次、seed `20261025`；每次重采样分别复利计算 annualized net CAGR 并取差值，报告 2.5%/50%/97.5% 分位和 95% 区间下界。禁止用重叠 252-session rolling windows 作为 bootstrap 样本。

## 逐日执行对账及失败检查

附件必须包含逐订单/逐日 Forge—Atropos 对账：订单 ID、目标缺口 ID、提交/剩余/成交数量、价格、费用、T+1 可卖股数、ADV/turnover 截断原因、现金和 NAV。任何无法解释的成交、费用、持仓、现金或奖励差异都判失败。

报告最终检查：

- 数据与 PIT 审计已签字，候选生成器与特征 manifest 已冻结。
- 所有策略匹配 100k 账户、80% gross exposure、T+1、费用和成交时点。
- Sharpe、波动、回撤、CAGR、成交率及相对基线全部使用规格规定的同一口径。
- 唯一 OOS 拼接日期上净 CAGR 为正，基础、成本压力、容量压力、组合严重压力分别通过各自风险及 Sharpe 门槛。
- 预注册 252-session 滚动窗中至少 `max(4, ceil(0.80 × window_count))` 个通过；所有窗口遵守绝对最大回撤/波动上限。
- 每个压力场景相对固定 Top-50 保持正 CAGR 增益；基础场景 paired bootstrap 95% 区间下界大于零。
- 最终结论严格为 `PASS`、`FAIL` 或 `INCOMPLETE`；`FAIL/INCOMPLETE` 均不启动 PPO。

本报告的 PASS 只允许进入分阶段 RL 研究，不代表策略未来盈利、资金安全或实盘准入。

