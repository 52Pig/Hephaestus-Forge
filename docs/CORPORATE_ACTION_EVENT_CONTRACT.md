# 公司行动事件契约

公司行动必须以可追溯事件进入 Forge/Atropos 账本。价格跳变、复权因子变化和 OHLC 异常只是待审核证据，不得自动转换为分红、送股或拆股。

`data/corporate_actions.py` 的 `CorporateActionEvent` 是唯一允许进入账本的原始事件格式；机器校验使用 `schemas/corporate_action_event.schema.json`。事件必须包含：

- `event_id`、标准交易所代码、`event_type`、`effective_date`
- 有符号的 `cash_delta`、`share_delta`、`sellable_share_delta`
- `source` 和 `source_hash`（`sha256:<64 位小写十六进制>`）

事件通过 `to_account_event()` 转换为日记录 `account_events`。转换后的 `effective_at` 必须带上海时区，`accounting_phase` 明确为 `PRE_DECISION` 或 `POST_DECISION`，并通过 `source_ref` 保留来源和哈希。重复 `event_id` 必须幂等，内容冲突必须失败。

当前数据质量目录中的 `corporate_action_*` 和 `ohlc_exclusions_*` 文件仅是检测器输出，缺少现金/股数变化和权威来源哈希，审计结果见 `outputs/corporate_action_candidate_audit_20261111.json`，不能作为事件账本。

历史停牌、上市/退市和涨跌停也不能从缺失 K 线或收益率推断。显式状态源使用 `data/trading_status.py` 的契约；缺字段、重复代码和无来源哈希的快照一律隔离并阻止候选池生成。
