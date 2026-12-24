# V19 第一阶段实现

本目录是 V19 的资源安全基线实现，当前只做两件事：

1. `data_audit.py`：按文件和交易日抽样检查 v9 数据，不把全量数据加载到内存。
2. `streaming_mlp.py`：按交易日、按 batch 流式训练数值基线，支持显存监控、AMP、梯度累积和 checkpoint 恢复。

运行前先完成审计：

```powershell
python experiments/2026Q4/v19/data_audit.py
```

训练示例：

```powershell
python experiments/2026Q4/v19/streaming_mlp.py --epochs 3 --batch-size 32 --max-dates 30
```

结果进入 `outputs/v19_streaming_mlp/`，日志进入 `logs/v19_streaming_mlp.log`。
