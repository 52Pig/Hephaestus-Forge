# v14实验执行指南

## 🎯 目标

提升模型排序能力：Spearman 0.0583 → 0.08+

---

## 📋 准备就绪的实验

### 实验1：Margin Ranking Loss
**文件**: `train_v14_margin_ranking_fixed.py`

**方法**: Pairwise ranking loss，直接优化相对排序

**预期**: Spearman > 0.08

**执行命令**:
```bash
cd D:/tool/pycharm_workspace/Hephaestus-Forge
python train_v14_margin_ranking_fixed.py 2>&1 | tee v14a_training.log
```

**预计时间**: 1-2小时

---

### 实验2：分类改造
**文件**: `train_v14b_classification_simple.py`

**方法**: 回归改为4分类，用分类概率排序

**预期**: Spearman > 0.08

**执行命令**:
```bash
cd D:/tool/pycharm_workspace/Hephaestus-Forge
python train_v14b_classification_simple.py 2>&1 | tee v14b_training.log
```

**预计时间**: 1-2小时

---

### 批量执行（推荐）
**文件**: `run_v14_experiments.py`

**执行命令**:
```bash
cd D:/tool/pycharm_workspace/Hephaestus-Forge
python run_v14_experiments.py 2>&1 | tee v14_experiments.log
```

**预计时间**: 2-4小时（自动依次执行所有实验）

---

## 📊 结果检查

### 查看训练日志

```bash
# Margin Ranking
tail -50 v14a_margin_ranking_training.log

# Classification
tail -50 v14b_classification_training.log

# 或查看统一日志
tail -100 v14_experiments.log
```

### 关键指标

在日志末尾查找：
```
Best: X.XXXX, v12: 0.0583
```

**成功标准**:
- Spearman > 0.08: ✓ 目标达成
- Spearman > 0.0583: ✓ 超过v12
- Spearman < 0.0583: ✗ 未达标

---

## 🔄 后续行动

### 场景A：有实验成功（Spearman > 0.08）

1. **完整评估**
   ```bash
   # 假设v14a最好
   python -c "
   import torch
   from recall.top10_exploration.config import get_top10_config
   from recall.top10_exploration.models.two_tower_model_v7 import TwoTowerRankerV7
   
   cfg = get_top10_config()
   model = TwoTowerRankerV7(cfg)
   
   checkpoint = torch.load('artifacts/checkpoints/v14_margin_ranking/best_model.pt')
   model.load_state_dict(checkpoint['model_state_dict'])
   
   print(f'Loaded best model: Spearman {checkpoint[\"spearman\"]:.4f}')
   "
   ```

2. **完整验证集评估**（计算Capture等指标）

3. **决定是否切换到v14**

### 场景B：所有实验失败（Spearman < 0.08）

**备选方向**：

1. **加大模型容量** (549K → 2-3M参数)
   - 复制v12训练脚本
   - 修改`hidden_dim`从256→512或1024
   - 重新训练

2. **Multi-horizon预测** (同时预测T+2, T+5, T+10)
   - 修改label构建
   - Multi-task learning

3. **使用v12 Top-10 Ranker模型**
   - 切换到更强的架构
   - 需要解决BERT依赖

### 场景C：部分成功（0.0583 < Spearman < 0.08）

- 分析哪个方向最有潜力
- 继续优化该方向（调参、增加epochs等）

---

## ⏰ 时间规划

**今晚（10月2日）**:
- 21:30-23:30: v14实验运行（2小时）
- 23:30-00:00: 检查结果，决定下一步

**明天上午（10月3日）**:
- 09:00: 检查hybrid策略自动运行结果
- 10:00: 根据v14结果继续优化或切换方向

**明天下午**:
- 继续模型优化
- 或开始部署最佳模型

---

## 🎯 成功标准

**最低要求**（必须）:
- ✅ Hybrid策略上线运行
- ✅ 板块分布正常（科创板 < 30%）
- ⏳ Capture > 10%
- ⏳ Spearman > 0.08

**理想目标**:
- Capture > 15%
- Spearman > 0.10
- 回撤 < 15%

---

## 📂 文件清单

**训练脚本**:
- `train_v14_margin_ranking_fixed.py`
- `train_v14b_classification_simple.py`
- `run_v14_experiments.py`

**待生成日志**:
- `v14a_margin_ranking_training.log`
- `v14b_classification_training.log`
- `v14_experiments.log`

**Checkpoints**:
- `checkpoints/v14_margin_ranking/best_model.pt`
- `checkpoints/v14b_classification/best.pt`

**文档**:
- `DAILY_PROGRESS_20261002.md` - 今日总结
- `V14_NEW_DIRECTIONS.md` - 方向brainstorm
- `V14_EXECUTION_GUIDE.md` - 本文件

---

## 🚀 立即执行

当Bash命令恢复后，立即运行：

```bash
cd D:/tool/pycharm_workspace/Hephaestus-Forge
nohup python run_v14_experiments.py > v14_experiments.log 2>&1 &
```

或分别运行：

```bash
# 实验1
python train_v14_margin_ranking_fixed.py 2>&1 | tee v14a_training.log

# 实验2  
python train_v14b_classification_simple.py 2>&1 | tee v14b_training.log
```

---

**状态**: 准备完毕，等待执行

**最后更新**: 2026-10-02 21:40
