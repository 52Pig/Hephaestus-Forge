# 实验目录

实验按季度或专题建立，例如 `experiments/2026Q4/alpha_baseline/`。每个实验目录至少包含：

```text
README.md       # 假设、数据、结论
configs/        # 实验配置
training/       # 训练入口
models/         # 实验模型
reports/        # 指标和图表
```

历史 v1-v18 文件暂保留在原位置以保证旧入口可运行；新实验不得继续在根目录创建 `vXX` 文件。
