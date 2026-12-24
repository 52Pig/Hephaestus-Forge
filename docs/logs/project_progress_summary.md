# Hephaestus-Forge 项目进展总结
生成时间: 2026-10-01

## 已完成的工作

### 1. MSE Baseline v12 模型（最佳模型）
- **训练完成**：2026-08-28，10 epochs
- **验证结果**：Capture 13.11%, Spearman 0.0583
- **超过GBDT baseline**：11.14% → 13.11%
- **模型参数**：549,796个
- **状态**：已保存在 `checkpoints/mse_baseline_v12_full/`

### 2. v9 GRPO 失败原因分析
- **问题**：Capture 9.13%（正），但 Spearman -0.0686（负相关）
- **根因**：
  - 严重偏好高波动股（分数 vs Vol20 相关性 0.5949）
  - GRPO 训练目标与评估目标脱节
  - 排序逻辑完全逆转
- **结论**：GRPO 路线放弃，MSE baseline 是正确方向

### 3. 独立推理服务
- **创建**：`recall/top10_exploration/export/run_v12_daily_picks.py`
- **功能**：使用 v12 模型进行每日选股
- **阻塞**：BERT 模型文件缺失

## 待推进的工作

### 优先级1：继续优化 v12
- **脚本已创建**：`train_mse_v12_extended.py`
- **计划**：从 epoch 10 继续训练到 epoch 30
- **优化**：cosine annealing learning rate schedule
- **评估**：每 5 epochs 评估一次，保存最佳模型

### 优先级2：模型集成（Ensemble）
- 集成 epoch 6-10 的多个 checkpoints
- 可能进一步提升 Capture

### 优先级3：解决 BERT 依赖
- 下载 bert-base-multilingual-cased 模型
- 或者使用预计算的 text embedding cache

## 关键结论

1. **MSE baseline > GRPO**：简单有效，避免训练坍缩
2. **v12 是最佳模型**：已验证，可投入使用
3. **继续训练有潜力**：当前只有 10 epochs，还有优化空间
