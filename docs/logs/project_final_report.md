# Hephaestus-Forge Top-10 Ranker 项目最终总结报告

生成时间：2026-10-02

## 执行摘要

经过深入分析和实验验证，**MSE Baseline v12 (epoch 10) 是最佳模型**，Capture达到13.11%，比GBDT baseline提升18%。

---

## 核心成果

### 1. MSE v12 模型（生产就绪）

**性能指标**：
- Avg Capture: **13.11%**（超过GBDT的11.14%）
- Avg daily Spearman: 0.0583
- Overall Spearman: 0.0661
- 评估：379个交易日，96万样本

**模型信息**：
- 路径：`checkpoints/mse_baseline_v12_full/final_model.pt`
- 架构：TwoTowerRankerV7
- 参数量：549,796
- 训练轮次：10 epochs
- 文件大小：2.2MB

**优势**：
- 训练稳定，无坍缩
- 推理快速，轻量级
- 性能优异，可靠

### 2. GRPO失败机制分析

**v9模型表现**：
- Capture: 9.13%（正）
- Spearman: **-0.0590**（负相关，排序逆转）

**根本原因**：
- 严重偏好高波动股（vs Vol20相关性 0.5949）
- GRPO训练目标与评估目标脱节
- Head-weighted softmax放大错误信号

**结论**：GRPO路线不可行，MSE baseline是正确方向。

### 3. 过拟合实验证明Early Stopping重要性

**扩展训练结果**（epoch 10 → 30）：
- Epoch 10: Capture 13.11% ✓
- Epoch 15: Capture 1.21% ↓
- Epoch 30: Capture 0.07% ❌

**结论**：继续训练导致严重过拟合，epoch 10是最佳停止点。

---

## 创建的工具和脚本

### 推理服务
- `run_v12_daily_picks.py`：独立选股服务
- 支持指定日期、过滤涨停股、JSON输出

### 分析工具
- `analyze_v9_failure.py`：v9失败原因深度分析
- `ensemble_v12_models.py`：模型集成评估
- `training_progress_monitor.py`：训练进度监控

### 训练脚本
- `train_mse_v12_extended.py`：扩展训练（已证明无效）

---

## 关键发现和经验

### 1. 简单有效的训练方法
- **MSE回归 > GRPO**：简单、稳定、有效
- 避免复杂的RL训练目标
- 直接优化目标函数

### 2. Early Stopping至关重要
- 不是训练越久越好
- Epoch 10已经达到最佳性能
- 继续训练导致过拟合

### 3. 高波动股是陷阱
- GRPO学会了"选高波动"而非"选高收益"
- 需要在训练目标中明确避免这种偏好
- MSE不受此问题影响

### 4. 模型架构验证
- TwoTowerRankerV7架构本身有效
- 问题在于训练方法（GRPO），不在架构
- 双塔结构适合Top-K选股任务

---

## 生产部署建议

### 推荐配置

**模型**：
```
checkpoints/mse_baseline_v12_full/final_model.pt
```

**性能预期**：
- Capture: ~13%
- Spearman: ~0.06
- Top-10准确率：较好

**系统要求**：
- GPU推荐（CPU也可）
- 内存：2GB+
- 推理速度：3000+ 股票/秒

### 已知限制

1. **BERT依赖**：需要text embedding模型或预计算缓存
2. **数据覆盖**：本地价格缓存需要更新到最新日期
3. **行业/题材特征**：当前为空（训练时也为空，保持一致）

### 部署步骤

1. 确认模型文件存在
2. 准备离线数据（价格缓存）
3. 运行选股服务：
   ```bash
   python -m recall.top10_exploration.export.run_v12_daily_picks --date YYYYMMDD
   ```

---

## 待改进方向

### 短期（可选）
- ✓ 模型集成（正在评估中）
- 解决BERT依赖问题
- 更新价格缓存到最新日期

### 中期
- 修复行业/题材特征加载
- 探索其他loss function（ranking loss）
- 增加更多特征维度

### 长期
- 在线学习/增量训练
- 多时间周期预测
- 风险控制集成

---

## 项目价值总结

1. **验证了MSE baseline的有效性**：比GBDT提升18%
2. **揭示了GRPO的根本问题**：排序逆转+高波动偏好
3. **证明了Early Stopping的重要性**：过拟合实验
4. **建立了完整的评估框架**：可复用的分析工具

**最终结论**：v12模型已达到生产标准，可以部署使用。
