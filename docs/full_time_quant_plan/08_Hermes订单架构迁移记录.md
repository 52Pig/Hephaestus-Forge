# Hermes 订单架构迁移记录

更新时间：2026-10-25

## 当前完成项

- Hermes 订单协议、SQLite 持久化、状态机、成交幂等和 QMT 适配器已建立。
- 启动时执行订单对账；对账异常时关闭实盘订单闸门。
- `Top10V8V1`、`DragonV6`、`DailyRotationV1`、`AIRiskV1` 已显式使用统一订单协议。
- 其余旧策略通过 `ManagedTrader` 兼容边界接入：所有 `order_stock()` 调用都会转换为 `OrderIntent`，不会绕过订单持久化和对账。
- 兼容边界支持同一逻辑信号复用确定性的 `client_order_id`，闸门关闭时拒绝新订单。
- AIRiskV1 和 DailyRotationV1 不再把“提交成功”当成“成交成功”：入场价、止损状态和清仓状态优先等待实际成交或券商持仓确认。
- 新增 `GatewayRouter` 和多通道适配契约：`MiniQMTGateway`、`PTradeGateway`、`BrokerApiGateway`、`FixGateway`、`CtpGateway`、`BrokerAlgoGateway`、`HostedStrategyGateway`、`PaperGateway`、`ManualApprovalGateway`。Mini QMT 当前默认启用；其他真实通道必须注入对应券商 SDK 客户端并完成账户授权。
- CTP 订单要求 `exchange`、`position_effect`、`hedge_flag` 等期货字段，不会把股票订单误发到期货通道。
- 条件单/算法单和券商托管策略作为独立通道，不伪装成普通限价单；必须支持任务标识、撤销/停止和状态查询。
- `OrderManager` 已处理“提交同步触发成交/撤单回报”的竞态，启动对账同时消费订单快照和历史成交。
- `PaperGateway` 已实现提交、成交、部分成交、撤单和回报回写，可用于离线故障演练。
- 外部 SDK 可通过 `gateway:<channel>` 配置节和 `module:factory` 插件工厂加载；没有厂商 SDK 或账户授权时，通道会保持不可用，不会伪造成功下单。
- 新增统一 `AccountSnapshot`、`PositionSnapshot` 和 `AccountGateway`；Mini QMT 与外部插件通道可提供账户、持仓和资金快照。
- 新增中央 `RiskManager`。实盘默认启用，资金、单笔敞口、总敞口、卖出可用数量和期货保证金不满足时在本地拒单并记录审计事件。

## 当前限制

旧策略还没有全部消费成交回报来更新自己的策略状态，因此“订单已提交”不能等同于“订单已成交”。这些策略需要逐个增加成交后的持仓、资金和批次状态更新。

## 验证结果

```text
pytest -q test/test_order_protocol.py test/test_managed_trader.py test/test_multi_gateway.py
17 passed
python -m compileall -q execution strategy run.py
```

## 2026-10-25 architecture hardening

- Order snapshots derive `PARTIALLY_FILLED` and `FILLED` from traded quantity when a broker sends a stale textual status.
- SQLite connections use WAL, a 30 second busy timeout, and schema `user_version=1` to make overlapping restart and reconciliation operations safer.
- `ManagedTrader` account, position, and order queries expose legacy QMT field names from the broker-neutral account gateway.
- `GatewayRouter` isolates order and fill query failures per channel and records `last_query_errors`. Startup reconciliation treats any such error as manual-review required, so one broken PTrade, CTP, or FIX channel cannot open the live gate.
- Startup reconciliation now also validates account identity, positive equity, non-negative cash, position ownership, duplicate positions, and available quantity bounds.
- `CtpGateway` now emits the standard CTP order field contract (`Direction`, `CombOffsetFlag`, `CombHedgeFlag`, `OrderPriceType`, `ExchangeID`, `InstrumentID`, `LimitPrice`, `VolumeTotalOriginal`, `InvestorID`, and `OrderRef`). The injected vendor client remains responsible for converting strings to its SDK enum constants and performing real柜台 login/session/reconnect handling.
- `CtpGateway.cancel()` now supports standard CTP action requests with `OrderSysID`, `FrontID`, `SessionID`, `OrderRef`, and `ActionFlag`, while retaining the generic client fallback.
- Generic gateway order/trade normalization now accepts common CTP field names (`OrderStatus`, `OrderSysID`, `OrderRef`, `VolumeTraded`, `TradeID`, `Volume`, `Price`, and `TradeTime`) and ignores empty trade rows.
- QMT callback health now exposes `connected` and `last_disconnect_reason`; `ManagedTrader.set_gate(False)` can immediately stop legacy submissions after a disconnect until reconciliation succeeds.
- The QMT callback bridge is now bound to `ManagedTrader` at startup; a disconnect automatically closes its order gate. Reconnection only updates connection health and does not reopen trading before a fresh reconciliation.
- `OrderManager` now owns a central submission gate. Runtime initializes it closed, and only clean startup reconciliation can open it; direct `OrderIntent` submissions and legacy managed submissions both respect the same state.
- The callback bridge closes the central gate on disconnect. A gate revision counter prevents an old reconciliation pass from reopening execution if a disconnect occurred during the check; reconnecting alone never opens it.
- `Top10V8V1`, `DragonV6`, `DailyRotationV1`, and `AIRiskV1` now check the live `OrderManager.submission_enabled` state on each run, so a stale account-map flag cannot keep strategy work running after a disconnect.
- `AccountRecoveryCoordinator` centralizes restart and disconnect recovery: it closes the gate, reconciles orders, fills, account, and positions, and opens only after a clean report.
- `QmtRecoverySupervisor` retries reconnect and subscription with bounded backoff. Reconnect success alone never resumes trading; a fresh reconciliation is required.
- Connection callback revisions detect races between `connect()`, `on_connected`, `on_disconnected`, and reconciliation. `AccountGateController` keeps the central manager, legacy facade, and account status flag synchronized; it cannot bypass the durable manager gate.
- `QmtRecoverySupervisor` now enters a sticky manual-review block when reconciliation finds unknown broker orders, missing local orders, gateway query errors, or account/position validation failures. While blocked it keeps the central gate closed and does not repeatedly reconnect and retry a durable mismatch.
- `reset_recovery()` is the explicit operator action for clearing that block. It clears subscription state, keeps the gate closed with `manual_review_reset_requires_reconciliation`, and requires a new connect/subscribe/reconcile cycle before trading can resume. Transient disconnect reports remain eligible for bounded automatic retry.
- Unexpected supervisor exceptions now also enter the same fail-closed manual-review state instead of being retried indefinitely.
- `QmtRecoverySupervisor.status()` exposes connection, subscription, gate, block reason, and latest reconciliation data for a monitoring panel or health endpoint without changing runtime state.
- Added read-only `execution.health.account_health()` and `runtime_health()` snapshots. They summarize account connectivity, subscription, submission gate, manual-review state, and reconciliation error counts without making broker calls; `MicroserviceManager.get_runtime_health()` exposes the aggregate for a local monitor.
- Verification: 41 focused tests passed; Python compilation and focused `git diff --check` passed.

## 下一步验收

1. 在可连接 QMT 的模拟盘完成重启、断网、重复回报、部分成交、撤单失败和券商拒单演练。
2. 对实际启用的旧策略增加成交回报消费和状态恢复测试。
3. 连续至少 20 个交易日生成每日订单、成交、持仓、资金和对账报告后，再考虑扩大资金规模。
