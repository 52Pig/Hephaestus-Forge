# 分层 RL 逐日数据契约

版本：`2.6.0`。机器可校验 Schema：[`rl_daily_record.schema.json`](../schemas/rl_daily_record.schema.json)；一条完整日记录示例：[`rl_daily_record.sample.json`](../examples/rl_daily_record.sample.json)。本契约描述一次交易日决策和该日执行/收盘记账结果。样例引用的风险配置版本为 `a_share_hierarchical_rl_100k_v4`；指标门槛和比较方案以该配置文件为准。线上建议先写入决策快照，再由订单/成交事件持续补全同一 `decision_id` 记录；历史回放落盘时合并为一条最终 JSON 记录。
契约补充：明确高层更新周期内候选/方向池的继承方式和候选快照可重建要求；逐日记录字段及机器可校验 JSON Schema 仍为 2.6.0。


## 时间与账本定义

- `trade_date` 是订单执行及奖励归属的交易日。高层可以在上个交易日收盘后决策，低层在本交易日开盘前决策。
- `decision_time_high` 仅在高层本次重新决策时填写；非高层更新日为 `null`。`eligible_pool` 和 `exit_target` 每天记录当日实际生效的方向池快照及池外旧仓退出意图。
- 候选快照只在预定高层更新日进入高层动作集合。两个更新日之间完整延续上次方向/资格：新候选不得直接进入低层池，候选出榜也不自动移除既有资格或触发 EXIT；停牌、ST/黑名单、涨跌停、T+1 和账户风控等执行限制仍逐日生效。`data_lineage.universe_snapshot_id` 必须能回指到不可变快照或内容寻址清单，至少包含 PIT 合格 universe、当日候选输出、候选生成规则/代码版本及当前持仓并集，足以还原高层完整动作集合；只有数据库临时查询 ID 而不能重建内容不合格。
- `decision_time_low` 必须晚于全部可用输入的 cutoff，并早于订单可成交时间。禁止用决策后数据构造状态。
- `actual_positions_before`、`actual_cash_before` 是低层决策前的真实账本；`actual_cash_*` 是总现金，`available_cash_*` 和 `frozen_cash_*` 分别记录可用/冻结金额，避免未成交订单占用资金被重复使用。`actual_positions_after`、现金字段和 `nav_after` 是本交易日收盘 mark-to-market、费用入账及成交回报处理后的账户快照，而不是下单时的目标仓位。持仓快照包含总股数、可卖股数、市值和 NAV 权重。`nav_before` 是决策前快照，`nav_reference_before` 是上一交易日收盘参考 NAV；奖励区间固定为上一交易日收盘到本交易日收盘，不能用盘前结算后的 `nav_before` 作为收益分母。
- `nav_after` 必须从真实成交、费用、持仓市值和现金计算。行情特征可以用 point-in-time 复权价格，但执行价和市值用原始未复权价格；分红、送转、配股、退市清算按实际账户事件入账。`reward_cost_adjusted` 是已含手续费、印花税、过户费及实际滑点影响的净值对数收益；与 `reward_log_return` 同义。训练奖励使用 log return；验收统计使用净简单收益 `r_t = exp(reward_log_return) - 1 = nav_after/nav_reference_before - 1`，因此 Sharpe/CAGR/bootstrap 指标口径与 V20 日收益统计一致。奖励主值默认等于净 log return，不把未验证的惩罚项混入主奖励。
- `target_positions` 是限仓位/整手换算后的期末目标股数；`orders` 是本日实际提交的订单。换手预算等约束可使订单只向目标推进一部分，因此目标差额必须写入 `deferred`，T+1 与涨跌停/停牌分别写入 `t1_blocked` 和 `limit_blocked`，已提交但未成交的余量写入 `unfilled`。各类数量必须互斥且能与目标差额核对。`actual_positions_after` 只写实际账本，不把未成交目标记成持仓。


## 成交量、成交额与复权口径

实现约束由 `data/market_data_contract.py` 强制执行：执行适配层必须收到
`volume_unit="shares"`，否则拒绝生成原始行情条；输入中的综合
`adj_factor` 不参与执行、估值、ADV 或参与率。只有已经证明不含现金分红等
其他公司行为的拆分专用因子，才能生成独立的
`volume_split_adjusted_shares` 特征。适配器不会把缺失的因子或单位猜成可用值。

执行、成交容量和 `ADV` 均使用原始未复权日线的真实成交量/成交额，不对实际成交股数或成交额做价格复权。容量以成交额为主：`ADV20(T-1)` 定义为 T-1 前最近 20 个交易所交易日（含 T-1）的每日原始成交额 `amount_cny` 算术平均；确认停牌或零成交的交易日记为零并计入 20 日分母，数据缺失而非确认停牌时该股票的 ADV 无效并禁止新开仓。不得将复权成交量用于订单参与率或容量计算。

模型量价特征须分列保存 `volume_raw_shares`、`amount_raw_cny` 和可选的 `volume_split_adjusted_shares`。默认 `volume_raw_shares` 保持原始股数，`amount_raw_cny` 保持原始人民币金额。若为跨送股、转增、拆并股的历史特征连续性提供 `volume_split_adjusted_shares`，只使用可追溯的股数单位变更比例；定义拆分专用价格乘数 `S_t = split_adjusted_price_t / raw_price_t` 后，历史股数口径换算为当前股数单位时 `volume_split_adjusted_shares_t = volume_raw_shares_t / S_t`。现金分红不调整成交量；供应商综合复权因子若混有分红、配股或其他公司行动，不能直接取倒数当成交量因子。每列的单位、公司行动类型、生效日、因子来源/版本、可见时间和缺失处理必须写入 feature manifest，并用公司行动前后 `raw_price × raw_volume`、成交额和换算股数边界样例审计。现有因子未完成拆分因子分解与核验前，禁用复权量特征，原始量价特征可继续作为独立候选评估。

`ADV20` 使用的 20 个市场交易日必须能由版本化交易日历重建。无法区分停牌零成交与行情文件缺失时，不得把缺失静默填零或从分母剔除；该股票该日容量标记为无效并排除新开仓，已持仓按保守风险规则管理。阶段 0 需验证 `amount_cny` 与 OHLC、成交量单位的一致性，并核验行情源是否对历史成交额做过供应商调整。

### 当前数据目录的适配边界

已盘点的两套分钟快照不是同一数据契约。`source_data/quant_data` 为按年份存放的历史逐行 JSON，抽样为 09:31–15:00 的 240 条记录，历史分钟 OHLC 已使用 `adj_factor/latest_adj_factor` 缩放；根目录 `quant_data` 抽样为未复权价格，包含 09:30 首分钟并通常有 241 条记录，且成交量单位与历史源存在差异。2024-05-06 的抽样中，根目录成交额与 `csv_data` 原始日线一致，但不能据此替代全量单位审计。根目录目前还有空日期文件；空文件必须保留为 `data_validity=missing`，不能当作停牌或零成交。

因此，执行、估值、ADV20 和参与率只能读取统一适配层产出的 `raw_price`、`raw_volume_shares`、`raw_amount_cny`；历史特征若使用 `feature_price_adjusted`，必须同时保存源路径、因子版本、分钟边界和可见时间。`latest_adj_factor` 若来自当前或未来参考日，只能用于诊断，不能生成历史决策时点的绝对价格特征。两套分钟源在完成单位、09:30 首分钟计量、重复成交额和 PIT 元数据核验前不得直接拼接。`total_mv/circ_mv` 等由当前证券资料生成的字段不能作为历史 PIT 市值。适配层未通过全量审计前，本契约不允许冻结训练切分或启动 PPO。
## PPO 动作概率约定

`high_action_prob.joint_log_prob` 与本次高层采样的 `high_action` 对应。逐股票概率也保存，便于审计和动作掩码校验。高层未更新的日期该对象为 `null`。

高层最多 10,000 只横截面动作（最多 5,000 个当日候选与最多 5,000 个当前持仓的去重并集）必须明确采用哪种联合分布，不能只存逐股边际概率。若 MVP 用共享上下文的 factorized masked categorical，`joint_log_prob` 等于所有股票所选合法动作 log-prob 之和；若方向池通过逐步无放回 slate 采样，必须记录采样顺序和每步条件概率/log-prob，边际概率仅用于审计，不能相乘代替组合动作概率。动作 mask（如已有持仓只允许 LONG/EXIT）必须在采样和概率重算中完全一致。方向池大小若有上限，该限制必须是策略分布的一部分并有正确概率，不能先采样再硬截断。

低层 actor 应直接在满足连续权重约束的可行域中采样 `low_action_post_projection.weights`，并在**该精确采样动作**上记录 `old_log_prob`；此字段为兼容调用方的命名，首版实际不做 actor 动作的事后投影。`feasible_set_id` 标识采样时使用的约束版本，不表示动作经过了二次变换。首版采用 Bernoulli 零点门控 + 条件 Beta 正权重的自回归分布并显式输出现金余量。池内零权重是低层权重分配向量的合法结果；门控不产生第二份方向/资格集合，也不得修改 `eligible_pool`。持仓仍为 LONG 但低层分配为零时可按普通再平衡卖出，股票仍留在 eligible_pool 并可在以后低层决策重新分配；高层 `EXIT` 表示撤销持有资格并持续设零目标。`low_action_pre_projection` 可存 actor 的原始参数、latent 样本或未约束提议，用于诊断，但不作为 PPO 的动作概率引用。不要对任意高斯样本做硬 clip/project 后仍把投影前 log-prob 声称为投影后动作的概率：多对一投影会产生不同的诱导分布和边界概率质量，单纯重命名字段不能修复策略梯度。

目标股数的整手取整、限价单、成交与部分成交属于环境/执行器转移，不属于低层连续策略动作。若以后让 actor 直接采样离散股数/订单，则必须为该离散动作定义自己的概率并按订单动作训练。环境的随机成交是转移随机性，不能伪装成策略动作。训练及回测必须使用同一撮合/费用约定，或通过相同状态与订单的逐笔对账证明等价；成交率、容量、参与率及滑点敏感性属于晋级门槛。

因此，完整因果链是：

```text
actor feasible action + old_log_prob
  -> target weights / cash
  -> deterministic execution planning and hard trading rules
  -> orders -> fills / unfilled
  -> actual account ledger -> close NAV -> net reward
```

Schema 能验证字段形状、时间顺序、权重和现金基本关系；策略概率与投影实现的数学一致性、成交账本/NAV 一致性还必须由训练环境测试和 Atropos 对账测试验证。

首版账户风控与收益验收数值统一定义在风险预算模板，不在逐日契约重复写死。契约中的 risk_control_events 记录每次触发时间、观测值、阈值、动作、影响标的、原目标/改写目标及是否锁存。首版账户为 10 万元；研究样本外最大回撤门槛暂定 15%，Sharpe、容量及比较基线的晋级门槛以风险预算配置为准。配置的 `risk_budget_version`（如 `a_share_hierarchical_rl_100k_v4`）与本逐日记录的 `schema_version`（2.6.0）是不同版本命名空间，不得混用或通过修改风险配置版本暗示记录 Schema 发生变化。以上均是触发和验收门槛，不保证实际回撤不会因跳空、封板、停牌或 T+1 超出阈值。评估日期留空直到 PIT 数据审计完成。

盘中亏损阈值按当前标记 NAV 对比上一交易日日终 NAV 监控；日终回撤阈值按日终 NAV 历史峰值计算。触发器动作及复位规则由同一版本风险预算配置定义，任何风控改写均保留原 actor 动作和 log-prob。

PPO 更新还必须能从记录还原低层随机排列、动作 mask、每步剩余预算和分布参数化版本；这些是自回归动作概率的一部分，不可只存最终权重后丢弃。Schema 2.6.0 在 `low_action_prob.rollout_context` 保存候选排列、RNG 种子/算法/流、mask 与逐步 exposure/industry/single-name cap；`data_lineage` 保存 rollout ID/seed 及高低层 policy version。`option_rollout` 保存高层 option/window/origin decision、计划与实际 K、step index、终止原因及折扣后累计收益。`training_trace` 保存高层 counterfactual advantage 和低层逐股票 factor advantage。推理记录可将 `training_trace` 置为 `null`；凡用于 PPO 更新的 rollout 必须非 null，并完整包含适用的优势字段。随机排列及 RNG 上下文必须与动作概率重算使用的原始值完全一致。

### Commission accounting for partial fills

For the MVP, minimum commission is charged once per submitted order (`order_id`), not once per fill. Let `N_k` be the cumulative notional of fills accepted for the order through fill k, `C_k` the commission already assessed before that fill, and `r`/`m` the configured commission rate/minimum. The commission recorded on fill k is the incremental amount `max(N_k * r, m) - C_k`; after booking it, the order's assessed commission is the cumulative total. An order with no fills incurs no commission. This keeps cash accounting correct as partial fills arrive, and the sum of fill commissions equals `max(total_filled_notional * r, m)`. Stamp duty and transfer fees remain calculated on each fill's notional. A canceled remainder is not charged. A replacement submitted as a new order ID is a new commission order.

This is the target contract. Atropos's broker lifecycle now corrects fill-model estimates to incremental order-level commission and reserves pending-buy cash against the remaining cumulative commission. Its stateless cost-model API still applies a minimum per call, so only broker-accepted fill fees are authoritative. Unit regression coverage is present; Stage 1 still requires deterministic Forge-versus-Atropos parity at every partial fill, equivalent-fill tests for open/VWAP/close models, and broker-confirmed fee/rounding settings before any RL training. See [`ATROPOS_FEE_ALIGNMENT.md`](ATROPOS_FEE_ALIGNMENT.md).

The current Atropos defaults are 0.025% commission, CNY 5 minimum, 0.05% sell stamp duty, and 0.001% transfer fee on both sides. The sample uses these rates for illustration. They are not broker-confirmed production rates; Stage 0 must reconcile rate tables, minimums, transfer-fee applicability, and currency rounding with the actual broker, then record the selected values in a versioned fee configuration.

## Schema versioning

Schema `2.6.0` is a breaking revision from `2.5.0` and `2.4.0`. It retains the 2.5.0 ledger additions (previous-session NAV references, explicit Asia/Shanghai timestamps, carried-order capacity accounting, target-gap quantities, mark provenance, non-cash ledger fields, event phases and sellable-share reconciliation) and adds reproducible PPO rollout context: option/window identity and duration, rollout seed/RNG stream, exact candidate permutation, per-step remaining caps, policy versions, and training advantages. Migrate old records only from source orders, fills, snapshots, rollout metadata and event history; never invent missing randomness, ordering, option duration or advantages, nor relabel an old record without validating the full cash, shares, NAV, reward, probability and risk invariants. This remains a pre-development contract, so no production record migration is expected.

## Point-in-time industry constraints

`projection_constraints.industry_by_symbol` records the point-in-time industry label for every symbol in `eligible_pool`; `data_lineage.industry_classification_version` identifies the classification snapshot. Every industry receiving positive low-level weight must have a configured `industry_caps` entry, and the sum of low-level weights in that industry must not exceed the cap. Do not use today's industry membership to validate historical actions.

## Order lifecycle fields

For each day, `orders` includes every newly submitted order and every prior order with a fill, cancellation, rejection, or remaining-quantity event on that day. Preserve its original `submitted_at`, stable `order_id`, and full original `qty`. `filled_qty_before` is the cumulative filled quantity before this trade date; `fills` contains only fills occurring on this trade date; `unfilled.remaining_qty` records the remaining quantity at the end of this day's processing, including a canceled or rejected remainder with its reason. `target_positions` must include every currently held security and every target security; use an explicit zero for an intended full exit. Sell fills must not exceed the opening `sellable_quantity` for that symbol; ending sellable quantity must be between zero and total quantity. A same-day buy is never sellable in the same record. Therefore, for each order, `filled_qty_before + sum(today fill qty) + end-of-day remaining_qty = original qty`; a fully filled order has zero remaining quantity and no `unfilled` row. This makes daily slices auditable without duplicating prior fills.

## Decision and execution chronology

All timestamps must include an explicit timezone. The high- and low-level feature cutoffs must not be later than their decision timestamps; a carried high-level decision has null action, probability, decision time, and high-level feature cutoff. Each newly submitted order quantity (`submitted_qty_today > 0`) is submitted no earlier than the low-level decision; a carried order retains its original earlier submission timestamp and contributes zero new submitted notional unless replaced. Its risk-only notional reference timestamp must be no later than the low-level feature cutoff. Every fill must occur after its order submission, on `trade_date`, and no later than `mark_time`. Corporate-action account events must also be effective on `trade_date` and no later than the NAV mark. The validator enforces these orderings; actual feature snapshot contents and cutoff provenance still require Stage 0 source audit.

## Execution risk metrics

`execution_risk_metrics` is the daily audit snapshot for order load, realized turnover, and capacity limits. `active_turnover` is a conservative gross opening-order-load ratio: sum the full notional of new order intent and the opening remainder of carried orders using point-in-time reference prices, add absolute BUY and SELL notionals, and divide by `nav_before`. It is frozen before same-day fills/cancellations and is the hard daily order-load budget; it is not realized turnover. `submitted_turnover` reports only new `submitted_qty_today`; `filled_turnover` uses actual fills and is the realized turnover report. All three divide buy plus sell notional by `nav_before`, but have different numerators and must not be interchanged. `trailing_adv_notional_by_symbol` stores point-in-time 20-session raw amount ADV in CNY; `adv_participation_by_symbol` equals the same gross opening order load per symbol divided by ADV. It is not netted across buy/sell sides; carried order remainder consumes capacity, and same-day cancellation/rejection does not retroactively release the recorded budget. The hard cap is `projection_constraints.max_adv_participation`, so the validator does not trust a self-reported cap in the metrics. Symbol maps must exactly match the orders included in the corresponding calculation. `notional_reference_price` is a point-in-time risk-measurement price only and must never be treated as a fill. The effective risk limits are identified by `data_lineage.risk_budget_version`. The ADV snapshot and calculation version are mandatory in `data_lineage.adv_snapshot_version`; a missing or non-PIT ADV snapshot invalidates the record.

## Account events

`account_events` records non-trade ledger changes such as dividends, bonus shares, splits, rights subscriptions, delisting settlements, and withholding tax. Each event has a stable ID, effective timestamp, optional security symbol, signed cash/share deltas, signed non-cash asset/liability deltas, `sellable_share_delta`, an `accounting_phase` and a source reference. `PRE_DECISION` events are already included in the opening snapshot and must not be applied again; `POST_DECISION` events are applied exactly once before close-of-day positions and NAV are calculated. Do not represent events as orders or fills. Reconcile event IDs idempotently so repeated broker or data-provider reports cannot double-book an event. The daily sample has no corporate-action event and therefore uses an empty array.

## Schema and sample fields

Semantic ledger checks are available with `python scripts/validation/validate_rl_daily_record.py [record.json]`. The script checks high-level masks/pools/exits and joint log-probability, low-level gate and transformed-Beta log-probability, feasible weights and cash constraints, order lifecycle quantities, target-gap classification, account events, cash/share ledgers, NAV, and rewards. It uses the Python standard library for semantic checks and runs Draft 2020-12 JSON Schema validation when `jsonschema` is installed.

## Version 2.6.0 additions

The rollout fields make the sampled action reproducible and its PPO likelihood auditable. `option_rollout` links each low-level step to the high-level option that authorized it and records planned/actual duration and terminal reason. `low_action_prob.rollout_context` persists the exact autoregressive symbol order, RNG provenance, mask and per-step remaining feasible caps. `data_lineage` binds the record to rollout and policy versions. `training_trace` stores counterfactual high-level and factorized low-level advantages; it is mandatory for PPO training records and may be null for inference-only records. The semantic validator checks internal consistency but cannot prove that a producer used a cryptographically trustworthy RNG or correct critic; deterministic replay and PPO ratio tests remain required.

## Version 2.5.0 retained additions

This release makes five previously implicit assumptions auditable. The previous-session close NAV is stored separately from the pre-decision account NAV, so pre-decision settlements and corporate actions cannot be mistaken for strategy return. Every position carries a point-in-time mark price, status and source. Orders include carried and newly submitted orders; the conservative `active_turnover` snapshot includes new intent plus opening carried remainder before same-day fills/cancels, while `submitted_turnover` reports new submissions separately. `unfilled.target_gap_qty` prevents canceled or replaced order remainders from being counted twice against the target. Account events declare `PRE_DECISION` or `POST_DECISION` and separately reconcile non-cash assets, liabilities and legally sellable shares. The validator requires Asia/Shanghai timestamps and checks all of these invariants.
 样例字段说明

机器 Schema 对常用字段施加类型与范围校验。哈希使用规范化状态序列化后 SHA-256；`*_state_hash` 旁边同时保存快照引用，确保可复现输入。股票代码统一使用 `000001.SZ` 等标准代码。订单、成交和持仓数量均为股数；费用金额使用人民币元；权重为 NAV 占比。

哈希按稳定字段顺序对状态 metadata 做 canonical JSON 序列化，并把股票特征数组转成 little-endian float32 C-order bytes、mask 转 uint8 bytes 后一起做 SHA-256；metadata 必须包含数组名称/形状/dtype、股票代码顺序、manifest、归一化器及数据版本。禁止 NaN/Inf，缺失值用显式 mask 加约定填充值。`*_state_hash` 旁同时保存快照引用，确保可复现输入。

`projection_constraints.lot_rules_by_symbol` 对每个代码记录买入整手和零股卖出规则，不能用单一 lot size 覆盖不同板块/品种。每笔 fill 保存成交参考价、佣金、印花税、过户费、费用合计和滑点成本；费用合计须等于分项和，滑点成本按 side、reference price、成交价和数量复算：买入为 (成交价-reference price)×数量，卖出为 (reference price-成交价)×数量；允许为负数，表示价格改善。样例费率仅为演示数值。

训练/回测的交叉字段校验器必须逐记录执行以下断言，不能只依赖 JSON Schema：

1. 高层更新时间为空时，高层新动作及其概率为空，方向池等于上次动作延续后的生效快照；有高层动作时，`eligible_pool` 等于本次/延续状态中 LONG 股票，`exit_target` 只包含 EXIT 且目标为零的股票。逐股 selected action 必须等于 `high_action`；非法 mask 动作概率为零，合法概率和为 1，联合 log-prob 与采样策略模式一致。
2. 低层动作权重的股票必须属于当前 `eligible_pool`；权重和加现金为 1，且满足总暴露、单票、行业和现金缓冲约束。`low_action_prob.old_log_prob` 必须由指定 distribution 对精确的 `low_action_post_projection.weights`（及必要的门控/顺序上下文）重算一致。
3. `target_positions` 按版本化价格、NAV 和整手规则由目标权重推导。每个订单的成交数量不超过订单量；`unfilled`、T+1/涨跌停阻止量、`deferred` 分类互斥，且订单/延期/阻塞后仍未完成的股数能解释目标与实际持仓差额。撤单/拒单有明确原因。
4. 总现金等于可用现金加冻结现金；成交现金流按买卖方向、成交价、费用与企业行为逐笔记账。每笔 fill 的 `fee = commission + stamp_tax + transfer_fee`；slippage 与 reference price/side/qty 一致。收盘 NAV 等于总现金、所有持仓市值和非现金资产之和，减去非现金负债；`reward_nav_return = nav_after/nav_reference_before - 1`，`reward_log_return = log(nav_after/nav_reference_before)`。首版 `reward_cost_adjusted = reward_total = reward_log_return`，`reward_penalty = 0`。
5. 所有决策时间早于所用订单成交时间；特征、universe、行情、日历、企业行为及执行规则快照版本存在且可读取，Normalizer 仅由训练数据拟合。

样例使用小型玩具账户展示一日链路，价格和手续费仅用于说明字段，不代表真实费率或建议参数。真实环境应把约束参数、特征版本、市场数据快照及执行模型版本纳入对应快照/审计存储。

