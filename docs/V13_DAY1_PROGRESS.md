# v13 Day 1 训练进度

**日期**: 2026-10-02  
**任务**: Phase 1 - ListNet Loss 快速原型  
**状态**: 🔄 训练中

---

## 训练配置

- **模型**: TwoTowerRankerV7（复用v12架构）
- **Loss**: ListNet (temperature=1.0)
- **Epochs**: 10
- **预计时间**: 3.5小时
- **Checkpoint目录**: `checkpoints/v13_listnet_fast/`

## 数据集

- **训练集**: 1939天（20170104~20241226），5,199,245样本
- **验证集**: 398天，1,197,994样本

## 核心改动

```python
# v12: MSE Loss
loss = F.mse_loss(scores, target)

# v13: ListNet Loss
pred_dist = F.softmax(pred / temperature, dim=0)
target_dist = F.softmax(target / temperature, dim=0)
loss = -torch.sum(target_dist * torch.log(pred_dist + 1e-10))
```

## 验收标准

| 指标 | v12 | Day 1目标 | 状态 |
|-----|-----|----------|------|
| Overall Spearman | 0.0661 | **>0.08** | ⏳ 待验证 |
| Avg Capture | 13.11% | >13% | ⏳ 待验证 |
| Avg Daily Spearman | 0.0583 | >0.07 | ⏳ 待验证 |

## 关键检查点

- **Epoch 5**: Overall Spearman应>0.07，否则需要调整策略
- **Epoch 10**: 最终评估，决定是否继续Day 2

## 监控

- **训练日志**: `logs/train_v13_listnet_fast.log`
- **后台任务ID**: b2j6vv7e5
- **启动时间**: 2026-10-02 16:24

---

## 训练时间线

| 时间 | 事件 |
|-----|------|
| 16:24 | ✅ 训练启动 |
| ~17:44 | 预计 Epoch 1 完成 |
| ~19:04 | 预计 Epoch 5 完成（关键检查点） |
| ~19:54 | 预计训练完成 |

---

## 风险和Plan B

**风险1**: Epoch 5 Spearman < 0.07
- **Plan B**: 立即调整temperature参数（试0.5, 2.0）或切换到Pairwise Ranking Loss

**风险2**: ListNet Loss不收敛
- **Plan B**: 混合Loss（0.3*MSE + 0.7*ListNet）

**风险3**: 所有方法失败
- **Plan B**: 回到v12，用ensemble（多随机种子）提升稳定性

---

## 下一步（今晚）

1. ⏳ 等待训练完成（预计19:54）
2. 📊 分析结果：
   - 如果Overall Spearman > 0.08 → Day 2: 混合Loss优化
   - 如果0.07-0.08 → 调整temperature后重试
   - 如果< 0.07 → 执行Plan B

3. 📝 记录findings，准备Day 2计划

---

**更新频率**: 每小时检查一次进度
