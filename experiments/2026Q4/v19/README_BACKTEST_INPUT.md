# V19 回测输入要求

`portfolio_backtest.py` 不会用收盘价伪造成交。接入真实缓存时，每个交易日、每只候选股必须能提供：

```text
code, score, open, close, volume, amount,
limit_up, limit_down, suspended,
buy_queue_empty, sell_queue_empty
```

缺少 `open`、`volume` 或交易状态时，回测必须停止并报告缺失字段，不能静默回退到 `close`。

建议在数据预处理阶段输出：

```text
right/{date}_open.npy
right/{date}_close.npy
right/{date}_high.npy
right/{date}_low.npy
right/{date}_volume.npy
right/{date}_amount.npy
right/{date}_limit_up.npy
right/{date}_limit_down.npy
right/{date}_suspended.npy
right/{date}_buy_queue_empty.npy
right/{date}_sell_queue_empty.npy
```

三种回测情景使用同一信号：

- 理想：参与率 100%，不模拟排队，仅用于诊断。
- 保守：参与率 10%，按实际费率和滑点，涨跌停排队不可成交。
- 压力：参与率 5%，扩大滑点，涨停买入和跌停卖出全部失败。

只有保守和压力情景都通过，模型结果才可以进入候选名单。
