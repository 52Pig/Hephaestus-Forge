# V20 实验目录

本目录包含 V20 的可交易标签、GBDT walk-forward、组合执行约束和回测审计代码。所有实验都遵守 `T 日收盘生成信号 → T+1 日开盘执行` 的时间契约。

## 关键模块

- `gbdt_tradable_labels.py`：生成 5/10/20 日可交易标签，退出价格与真实开盘执行对齐。
- `score_gbdt_feed.py`：按训练年、验证年、测试年滚动训练并输出信号。
- `build_execution_feed.py`：把信号连接到下一交易日开盘 bar，并保留全量可执行 bar 供旧持仓估值和卖出。
- `constrained_backtest.py`：现金约束、100 股整手、T+1、涨跌停、停牌、部分成交、拒单和持仓缓冲。
- `run_walk_forward.py`：执行连续多年严格滚动回测。
- `run_rebalance_suite.py`：流式读取分年度 execution feed，运行每日、5 日、10 日和 10 日压力场景。
- `state_audit.py`、`reproducibility_audit.py`、`acceptance_report.py`：检查资产恒等式、确定性和基础验收门槛。
- `report_exports.py`：导出净值曲线、年度收益和月度收益 CSV。

## 测试

```text
python -m pytest -q experiments/2026Q4/v20
```

当前测试结果：34 passed。

## 严格滚动回测

```text
python experiments/2026Q4/v20/run_walk_forward.py outputs/v19_execution_cache_2017_2025 --output-dir outputs/v20_walk_forward_strict_v2 --start-test-year 2021 --end-test-year 2025 --max-rows 500 --top-k 10 --max-turnover 0.5 --keep-rank 20 --minimum-days 0
```

该命令输出 2021—2025 的年度信号、执行 feed、连续组合报告和 walk-forward 汇总。输入按日期流式读取，避免把多年数据一次性加载到内存。

## 再平衡场景

```text
python experiments/2026Q4/v20/run_rebalance_suite.py --execution-dir outputs/v20_walk_forward_strict_v2 --output-dir outputs/v20_rebalance_suite_v2 --start-year 2021 --end-year 2025 --top-k 10 --max-turnover 0.5 --keep-rank 20 --minimum-days 0
```

结果目录包含：

- `daily.json`、`rebalance_5d.json`、`rebalance_10d.json`、`rebalance_10d_stress.json`；
- 每个场景的 `equity_curve.csv`、`equity_curve.png`、`period_returns.png`、`yearly_returns.csv`、`monthly_returns.csv`；
- `rebalance_suite_summary.json`，汇总状态审计和基础验收结果。

最新 10 日场景累计收益 6.24%、年化收益 1.27%、Sharpe 0.159、最大回撤 -40.58%；压力场景累计收益 3.69%、Sharpe 0.128、最大回撤 -39.74%。结果已通过状态和复现审计，但尚未达到高夏普生产目标，`go_live` 保持 `false`。

开发和评审必须遵守 [`docs/code_review.md`](../../../docs/code_review.md)。

## 防御性风险覆盖实验

`build_execution_feed.py` 会在不读取未来数据的前提下记录 T 日市场状态；`constrained_backtest.py` 的 `exposure_mode=defensive` 会在再平衡时降低风险暴露。运行方式：

```text
python experiments/2026Q4/v20/run_rebalance_suite.py --execution-dir outputs/v20_execution_regime_v2 --output-dir outputs/v20_regime_suite_v3 --start-year 2021 --end-year 2025 --scenario rebalance_10d_defensive --top-k 10 --max-turnover 0.5 --keep-rank 20 --minimum-days 0
```

标准成交下累计收益 8.70%、Sharpe 0.191、最大回撤 -38.03%；压力成交下累计收益 -3.97%，所以该实验仅作为候选风险覆盖层，尚未替换主基线。

## 策略硬性目标

截图中的要求属于策略验收条件，不是图表样式：回测区间必须为 `20180129–20260529`，最终净值至少 `10.3`，年化收益率至少 `32.29%`，最大回撤不低于 `-11.31%`。`strategy_target_gate.py` 会同时检查区间和三项指标；当前缓存只到 `20251231`，因此任何当前报告都不能标记为达标。

当前主基线是：信号日历史 20 日波动率低优先、信号日成交额至少横截面中位数、Top-20 等权、每 10 个交易日调仓、保留 20 名持仓缓冲、最大换手率 50%，T 日收盘信号、T+1 日开盘执行，并计入手续费、印花税、过户费、涨跌停、停牌、整手和部分成交约束。


## Storage note (2026-11-17)

Generated JSONL signal, execution, and prediction feeds under `outputs/` were removed to reclaim disk space. The reports and summaries remain. Rerun the walk-forward command above to regenerate the feeds before running the rebalance command. The retained V20 source cache is `outputs/v19_execution_cache_2017_2025/`. See [the cleanup record](../../../docs/OUTPUTS_STORAGE_CLEANUP_20261117.md).
