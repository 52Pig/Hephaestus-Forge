# v13 ListNet 实验失败分析

**实验时间**: 2026-10-02 16:24-18:02  
**结果**: ❌ 失败，比v12更差

---

## 完整训练结果

| Epoch | ListNet Loss | Overall Spearman | Avg Daily Spearman | Avg Capture |
|-------|--------------|------------------|-------------------|-------------|
| 1 | 6.090396 | 0.0467 | 0.0495 | 0.97% |
| 2 | 6.090395 | **0.0487** | 0.0561 | 0.86% |
| 3 | 6.090395 | 0.0407 | 0.0617 | 0.41% |
| 4 | 6.090395 | 0.0188 | 0.0300 | -0.30% |
| **v12 (baseline)** | - | **0.0661** | **0.0583** | **13.11%** |

### 关键发现

1. **Loss完全不动**: 6.090395-6.090396（4位小数不变）
2. **Spearman持续下降**: 0.0487 → 0.0188（越训练越差）
3. **Capture崩溃**: 0.97% → -0.30%（负收益）
4. **远低于v12**: v12的Spearman=0.0661, Capture=13.11%

---

## 失败根因分析

### 1. Loss饱和 - 梯度消失

```python
# ListNet在512样本chunk上计算
pred_dist = F.softmax(pred / 1.0, dim=0)
target_dist = F.softmax(target / 1.0, dim=0)
loss = -torch.sum(target_dist * torch.log(pred_dist + 1e-10))

# 问题：
# - 512只股票的收益率分布很平坦（大部分在-5%到+5%）
# - softmax(平坦分布) ≈ 均匀分布
# - 均匀分布之间的KL散度很小 → 梯度极小 → 模型几乎不更新
```

**证据**: Loss从6.090396只降到6.090395（万分之一的变化）

### 2. Chunk-wise优化错配

- **ListNet优化的是**: 512样本chunk内的相对排序
- **Top-10选股需要的是**: 全市场3000+股票的全局排序
- **问题**: 局部最优≠全局最优

例子：
```
Chunk A: 前512只股票，模型学会了其中的排序
Chunk B: 后512只股票，模型学会了其中的排序
但是：Chunk A的第1名 vs Chunk B的第1名，谁更好？模型不知道
```

### 3. Temperature=1.0不合适

- temperature太大 → softmax分布太平滑 → 区分度不够
- 应该用更小的temperature（如0.1）让分布更尖锐

### 4. 训练4个epoch就过拟合

- Epoch 2: Spearman达到最高0.0487
- Epoch 3-4: 持续下降
- 说明ListNet很容易过拟合到训练集的局部特征

---

## 为什么v12的MSE Loss更好？

```python
# MSE Loss
loss = (pred - target)²

# 优点：
# 1. 梯度明确: ∂loss/∂pred = 2(pred - target)
# 2. 不依赖batch内的相对关系，每个样本独立优化
# 3. 稳定收敛（v12训练10 epochs，loss从1.777降到1.308）

# ListNet Loss
loss = -Σ(target_dist * log(pred_dist))

# 问题：
# 1. 梯度依赖整个batch的分布
# 2. 如果batch内样本差异小（金融市场常见），梯度很小
# 3. 容易陷入局部最优
```

---

## 结论

**ListNet Loss不适合这个任务**，原因：
1. ❌ 金融收益率分布太平坦，softmax后几乎均匀
2. ❌ Chunk-wise训练与全局排序任务不匹配
3. ❌ 梯度消失导致模型无法有效学习
4. ✅ **MSE Loss虽然不直接优化排序，但至少能稳定训练**

---

## 立即Plan B: 回到MSE，但改进架构/训练策略

既然Loss层面的优化失败了，需要在**模型容量**和**训练策略**上突破：

### Option 1: 更大的模型（推荐）
- v12参数量: 549K
- v13目标: 2M-3M（扩大hidden_dim, num_layers）
- 假设：v12的排序能力弱是因为容量不足，无法捕捉复杂的收益模式

### Option 2: Ensemble（最保险）
- 训练3-5个v12（不同随机种子）
- 预测时平均分数
- 预期提升：+1-2% Capture，Spearman +0.01-0.02

### Option 3: 数据增强 + 更激进训练
- Temporal Mixup
- 更大learning rate
- 更多epochs（20-30）
- Cosine annealing

---

## 时间约束下的选择（假期剩余4天）

**今晚（10月2日）**: 立即启动Option 2（Ensemble）
- 最快见效：3-4小时完成
- 风险最低：v12已验证可用
- 预期：Spearman 0.066 → 0.075+

**明天（10月3日）**: Option 1（大模型）
- 需要1天训练+调试
- 风险中等：容量提升不一定带来效果提升
- 预期：Spearman 0.066 → 0.08+（如果成功）

**10月4-6日**: 根据前两天结果决定
- 如果Ensemble+大模型都成功 → 综合两者
- 如果都失败 → 放弃排序优化，专注提升Capture

---

**下一步行动（立即）**:
1. 停止v13 ListNet相关工作
2. 启动v12 Ensemble训练（3个种子）
3. 并行准备大模型训练脚本
