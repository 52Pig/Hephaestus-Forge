# V19 资源安全训练实现规范

本规范用于所有 V19 训练脚本，目标是让数据像流水一样经过 CPU 和 GPU，而不是把整个数据集一次性堆进内存。

## 1. 推荐训练循环

训练循环应满足以下生命周期：

```python
for date in train_dates:
    day_dataset = load_one_date_lazy(date)

    for batch in day_dataset:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        with autocast_context:
            output = model(batch)
            loss = loss_fn(output, batch)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), max_norm)
        scaler.step(optimizer)
        scaler.update()

        del output, loss, batch

    release_date_cache()
```

关键要求：

- batch 不跨越无限日期。
- 不把 GPU tensor 追加进 Python 列表。
- 日志只保存 `loss.item()`、指标标量和必要的计数。
- 梯度累积时只累积梯度，不保留计算图；达到累积步数才执行 `optimizer.step()`。
- 验证使用 `torch.inference_mode()`，并逐日写出预测结果。

## 2. 数据加载

优先使用 `.npy` memmap、Parquet 分片或等价的按需读取格式。Dataset 的 `__getitem__` 只读取当前行或当前股票切片，不能在初始化时加载全量特征。

DataLoader 初始配置建议：

```yaml
batch_size: 32
num_workers: 0
pin_memory: false
prefetch_factor: 2
persistent_workers: false
max_open_dates_cache: 2
```

确认 RSS 和显存稳定后，再逐项增加 batch、worker 或 pin memory。每次只能修改一个资源参数。

## 3. 显存预算

每个模型运行前记录：

- 物理显存总量。
- 模型参数和优化器状态大小。
- 单个 batch 输入大小。
- forward、backward 和 optimizer step 的峰值显存。
- AMP 开关和实际 dtype。

默认预算：

```text
模型与优化器 <= 30% 物理显存
单 batch 峰值 <= 50% 物理显存
系统/驱动/CUDA 预留 >= 20%
紧急退避空间 >= 10%
```

不满足预算时优先按以下顺序处理：减小 batch、关闭预取、减少序列长度、减少模型宽度、使用梯度累积，最后才考虑混合精度。不能通过持续调用 `empty_cache()` 掩盖超预算。

## 4. OOM 保护

训练器必须捕获 CUDA OOM 和 RAM 压力事件：

1. 立即停止当前 batch 的计算。
2. 保存最近一次完整 step 的 checkpoint。
3. 删除 batch、输出和临时 tensor。
4. 降低 batch size 或关闭 AMP/worker 后重试，最多有限次数。
5. 连续失败则安全退出并记录原因。

checkpoint 至少包含模型、优化器、调度器、AMP scaler、epoch、日期、step、随机状态和配置哈希。

## 5. 显存泄漏检查

每隔固定 step 记录：

```python
torch.cuda.memory_allocated()
torch.cuda.memory_reserved()
torch.cuda.max_memory_allocated()
```

如果在相同 batch 规模下 allocated 持续增长，优先排查：

- `loss` 或 `output` 被追加到列表。
- 日志对象保存了 GPU tensor。
- `retain_graph=True` 被误用。
- hook、缓存或闭包持有计算图。
- 验证阶段没有关闭梯度。
- 多进程重复加载模型或数据。

## 6. 评估和结果写入

评估按交易日分批完成，CPU 端只保留当日指标和有限窗口统计。完整预测结果分片写入 `outputs/` 或实验报告目录，禁止累计在 GPU 或单个 Python 列表中。

## 7. 开发顺序

每个新模型必须按顺序通过：

1. 单样本 shape 测试。
2. 单 batch forward/backward 测试。
3. 1000 样本资源测试。
4. 1 个交易日流式训练。
5. 1 个月滚动训练。
6. 完整训练窗口。

任一步出现显存持续增长、CPU 内存线性增长、无法恢复的 OOM 或数据重复加载，都必须先修复训练基础设施，再继续模型实验。

