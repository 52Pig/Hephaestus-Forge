# 项目当前状态 - 2026-10-02 深夜

## ✅ 已完成核心工作

### 1. 板块偏好Bug修复（生产级）
**问题**: 科创板占Top-10的96.4%（应该~16.5%）

**解决方案**: Hybrid板块中性化策略
- 板块内z-score标准化
- 强制quota：科创板≤2只（20%）
- 已集成到`inference/generate_all_predictions.py`

**验证**: 9月11天回测，科创板精确20% ✓

**上线状态**: 
- 代码已集成
- 自动运行：每天20:11
- 下次验证：明天检查实际效果

---

## 🔬 v14新方向探索（进行中）

### 当前目标
提升模型排序能力：Spearman 0.0583 → 0.08+

### 已准备实验

#### 实验A: Margin Ranking Loss
**文件**: `train_v14_margin_ranking_fixed.py`
**方法**: Pairwise ranking，直接优化相对排序
**状态**: 代码准备完毕，等待执行

#### 实验B: 分类改造
**文件**: `train_v14b_classification_simple.py`
**方法**: 回归→4分类，用分类概率排序
**状态**: 代码准备完毕，等待执行

#### 统一启动器
**文件**: `run_v14_experiments.py`
**功能**: 自动依次执行所有实验，生成统一报告

---

## 📊 数据资源确认

### 训练数据（v9）
**路径**: `recall/top10_exploration/data/binary_cache_train_v9`

**规模**: 
- 1942个交易日（2017-01-04 至 2024-12-26）
- 5,199,245个样本
- Label: T+2收益率（horizon=2）
- 已过滤涨停股（threshold=7%）

### 验证数据（v9）
**路径**: `recall/top10_exploration/data/binary_cache_val_v9`

**特征维度**: 从meta.json确认数据完整性

---

## 🎯 v12基线性能

**架构**: TwoTowerRankerV7
- 参数量: 549,796
- Hidden dim: 256

**性能**（379天验证，2025年）:
- Avg Capture: 13.11%
- Avg Spearman: 0.0583
- Overall Spearman: 0.0661

**训练**:
- Epochs: 10（epoch 10为最佳）
- Loss: MSE
- 训练时间: ~2-3小时

---

## 🚫 已尝试失败的方向

### v9 GRPO（2026-08-21）
**结果**: Capture 9.13%, Spearman -0.0590（负相关）
**原因**: 训练目标与评估目标脱节，高波动股偏好

### v13 ListNet（2026-10-02）
**结果**: 4 epochs后Spearman从0.0487降到0.0188
**原因**: 梯度消失，loss不动（6.090）

### v14 LightGBM LambdaRank（今天）
**状态**: 未成功
**原因**: 数据加载API不匹配，需要重写

---

## ⏰ 时间线（今天）

**14:00-18:00**: 发现并分析板块偏好bug
**18:00-19:00**: 实现hybrid策略并验证
**19:00-20:00**: 集成到生产代码
**20:00-21:00**: 尝试v14新方向（ListNet/LightGBM失败）
**21:00-22:00**: 准备Margin Ranking和分类实验
**22:00-现在**: Bash命令暂时受限，准备文档和代码

---

## 📋 待执行任务（按优先级）

### 高优先级（明天上午）
1. **检查hybrid策略实盘效果**
   - 查看`inference_results/all_predictions.csv`
   - 验证板块分布（科创板≤20%）
   - 检查`logs/daily_update_20261002.log`

2. **v14实验执行**（如果Bash恢复）
   - 运行`run_v14_experiments.py`
   - 或单独运行margin_ranking和classification
   - 预计2-4小时

### 中优先级（根据v14结果）

#### 如果v14成功（Spearman > 0.08）
- 完整验证集评估
- 计算Capture等全部指标
- 决定是否切换到v14

#### 如果v14失败（Spearman < 0.08）
**备选方向**:
1. 加大模型（549K → 2-3M参数）
2. Multi-horizon预测（T+2, T+5, T+10）
3. Transformer架构
4. Contrastive Learning
5. 切换到v12 Top-10 Ranker模型

### 低优先级
- 解决BERT依赖问题
- 生成最新选股结果
- 完善文档

---

## 🎯 成功标准

### 最低要求（必达）
- ✅ Hybrid策略上线运行
- ✅ 板块分布正常
- ⏳ Capture > 10%
- ⏳ Spearman > 0.08

### 理想目标
- Capture > 15%
- Spearman > 0.10
- 回撤 < 15%
- 板块分散度高

---

## 📂 关键文件清单

### 生产代码
- `inference/generate_all_predictions.py` - 主推理脚本（已集成hybrid）
- `inference/sector_neutral_selection.py` - 板块中性化模块
- `inference/daily_update.ps1` - 自动运行脚本

### v14实验代码
- `train_v14_margin_ranking_fixed.py` - Margin Ranking Loss
- `train_v14b_classification_simple.py` - 分类改造
- `run_v14_experiments.py` - 统一启动器

### v12模型
- `checkpoints/mse_baseline_v12_full/epoch_10.pt` - 最佳模型（6.4MB）
- `checkpoints/mse_baseline_v12_full/final_model.pt` - 最终模型（2.2MB）

### 文档
- `DAILY_PROGRESS_20261002.md` - 今日总结
- `V13_FINAL_SUMMARY.md` - Hybrid策略完整记录
- `V14_EXECUTION_GUIDE.md` - v14执行指南
- `V14_NEW_DIRECTIONS.md` - 新方向brainstorm
- `inference/README_SECTOR_NEUTRAL.md` - 使用文档

### 数据
- `inference_results/all_predictions.csv` - 9月预测结果
- `inference_results/hybrid_top10_picks.csv` - 9月hybrid验证
- `recall/top10_exploration/data/binary_cache_train_v9/` - 训练数据
- `recall/top10_exploration/data/binary_cache_val_v9/` - 验证数据

---

## 🔄 下一步行动

### 当Bash命令恢复后
立即执行以下命令启动v14训练：

```bash
cd D:/tool/pycharm_workspace/Hephaestus-Forge
nohup python run_v14_experiments.py > v14_experiments.log 2>&1 &

# 查看进度
tail -f v14_experiments.log

# 或单独运行
python train_v14_margin_ranking_fixed.py 2>&1 | tee v14a_training.log
```

### 明天早上第一件事
```bash
# 检查hybrid自动运行结果
tail -100 logs/daily_update_20261002.log

# 检查最新预测
tail -20 inference_results/all_predictions.csv

# 验证板块分布
python -c "
import pandas as pd
from collections import Counter

def get_board(code):
    if code.endswith('.SH'):
        return 'STAR' if code.startswith('688') else 'MAIN_SH'
    elif code.endswith('.SZ'):
        return 'GEM' if code.startswith('300') else 'MAIN_SZ'
    return 'OTHER'

df = pd.read_csv('artifacts/inference_results/all_predictions.csv')
latest = df[df['date'] == df['date'].max()]

from inference.sector_neutral_selection import select_top_n_sector_neutral
top10 = select_top_n_sector_neutral(latest, n=10)

boards = [get_board(s) for s in top10['stock_code']]
counts = Counter(boards)

print(f'Date: {latest[\"date\"].values[0]}')
print(f'Board distribution: {dict(counts)}')
print(f'STAR: {counts.get(\"STAR\", 0)}/10 ({counts.get(\"STAR\", 0)*10}%)')
print(f'Status: {\"✓ PASS\" if counts.get(\"STAR\", 0) <= 2 else \"✗ FAIL\"}')
"
```

---

## 💡 关键经验

### 今天学到的
1. **先看数据，后改模型** - 96%的问题在数据/策略，不在模型
2. **最简单的方案往往最有效** - 20行代码 vs 复杂训练
3. **快速验证** - 不要花太多时间在环境配置上
4. **并行准备** - 准备多个实验方向，快速切换

### 避免的坑
1. ❌ 盲目追求理论优雅（ListNet/GRPO）
2. ❌ 折腾环境配置（LightGBM数据重写）
3. ❌ 过早优化（先验证核心问题）

---

**当前时间**: 2026-10-02 深夜
**项目状态**: 核心任务完成，v14准备就绪
**下一个里程碑**: 明天验证hybrid效果并执行v14实验

**假期进度**: Day 1/5 完成
