# 项目进展总结 - 2026-10-02 晚

## 🎯 假期目标

交付一个生产可用的股票排序模型，Capture > 10%, Spearman > 0.08

---

## ✅ 今日完成工作

### 1. 发现并修复板块偏好Bug

**问题**：生产模型96.4%选科创板（应该16.5%）

**根因**：选股策略bug，不是模型问题
- 科创板标准差大(8.25 vs 主板6.6)
- 直接取最高分→全选科创板异常值

**解决方案**：Hybrid板块中性化
- 板块内z-score标准化
- 强制quota：科创板最多2只(20%)
- 已集成到`generate_all_predictions.py`

**验证结果**：
- 9月数据：科创板 96.4% → 20.0% ✓
- 代码已上线，今晚20:11自动运行

**文件**：
- `inference/sector_neutral_selection.py`
- `V13_FINAL_SUMMARY.md`
- `inference/README_SECTOR_NEUTRAL.md`

---

### 2. 启动v14新方向探索

**动机**：v12 Spearman只有0.0583，排序能力太弱

**尝试方向**：

#### A. LightGBM LambdaRank
- **状态**：❌ 失败（数据结构不匹配）
- **原因**：需要重写数据加载逻辑
- **耗时**：30分钟

#### B. ListMLE Loss
- **状态**：❌ 失败（配置路径问题）
- **原因**：环境配置问题
- **耗时**：20分钟

#### C. Margin Ranking Loss ⏳
- **状态**：🟡 训练中
- **方法**：基于v12代码，改MSE为pairwise ranking loss
- **预期**：Spearman > 0.08
- **脚本**：`train_v14_margin_ranking.py`

---

## 📊 核心数据

### v12 MSE Baseline（当前最佳）
- Avg Capture: 13.11%
- Avg Spearman: 0.0583
- Overall Spearman: 0.0661
- 训练：1943天 (2017-2024), 6.57M样本
- 验证：379天 (2025), 959K样本
- 参数：549,796

### v9 GRPO（失败）
- Capture: 9.13%
- Spearman: -0.0590（负相关，排序反转）
- 根因：高波动偏好bug

### v13 ListNet（失败）
- 4 epochs后停止
- Spearman: 0.0487 → 0.0188（下降）
- 根因：梯度消失

---

## 🔄 当前进行中

### 1. v14 Margin Ranking Loss训练
- **后台任务ID**: bt0va9qch
- **预计时间**: ~1小时
- **检查方法**: 读取output文件看进度

### 2. Hybrid策略自动运行
- **时间**: 今晚20:11
- **验证**: 明天检查板块分布

---

## 💡 关键学习

### 错误的方向
1. ❌ 盲目改模型架构（没看实盘数据）
2. ❌ 追求理论优雅（ListNet/GRPO理论上好但实际崩溃）
3. ❌ 折腾环境（LightGBM数据加载重写）

### 正确的方向
1. ✅ 先看实盘数据（发现板块偏好bug）
2. ✅ 最简单方案（20行代码修复）
3. ✅ 基于已有代码快速迭代（Margin Ranking）

### 核心教训
**"先看数据，后改模型"** - 96%的问题在数据/策略，不在模型

---

## 📋 明天计划

### 场景A：Margin Ranking成功（Spearman > 0.08）
1. ✅ 完整评估（按日期Capture分析）
2. ✅ 保存模型
3. ✅ 对比v12决定是否切换
4. ✅ 文档记录

### 场景B：Margin Ranking失败
**备选方案**（按优先级）：

1. **分类改造**（2小时）
   - 回归→4分类
   - CrossEntropy loss
   
2. **加大模型**（3小时）
   - 549K → 2-3M参数
   - Transformer架构
   
3. **Multi-horizon预测**（3小时）
   - 同时预测T+2, T+5, T+10
   - 加权组合

4. **Contrastive Learning**（4小时）
   - Pairwise对比学习
   - 直接优化"好股票vs坏股票"

5. **切换到v12模型**（如果其他都失败）
   - v12 Top-10 Ranker架构
   - 需要解决BERT依赖

### 场景C：等待Margin Ranking结果
- 继续实现其他快速实验（分类/多horizon）
- 并行测试多个方向

---

## 🎯 成功标准

### 最低要求（必须达成）
- ✅ 板块分布正常（科创板 < 30%）
- ✅ 系统稳定运行
- ⏳ Capture > 10%
- ⏳ Spearman > 0.08

### 理想目标
- Capture > 15%
- Spearman > 0.10
- 最大回撤 < 15%

---

## 📂 重要文件索引

### 代码
- `inference/sector_neutral_selection.py` - 板块中性化模块
- `inference/generate_all_predictions.py` - 生产推理（已集成hybrid）
- `train_v14_margin_ranking.py` - Margin Ranking实验
- `recall/top10_exploration/training/train_mse_baseline_v12_full.py` - v12训练脚本

### 文档
- `V13_FINAL_SUMMARY.md` - 板块偏好bug修复完整总结
- `V14_NEW_DIRECTIONS.md` - 新方向brainstorming
- `inference/README_SECTOR_NEUTRAL.md` - Hybrid策略使用文档
- `V13_LISTNET_FAILURE_ANALYSIS.md` - ListNet失败分析

### 数据
- `inference_results/all_predictions.csv` - 9月生产预测
- `inference_results/hybrid_top10_picks.csv` - 9月hybrid验证结果

### Checkpoints
- `checkpoints/mse_baseline_v12_full/epoch_10.pt` - v12最佳模型
- `checkpoints/v14_margin_ranking/` - v14训练中

---

## ⏰ 时间线

**2026-10-02**
- 09:00 - 发现板块偏好bug
- 12:00 - 实现hybrid策略
- 15:00 - 验证通过，集成上线
- 18:00 - 启动v14新方向探索
- 19:00 - LightGBM失败
- 20:00 - ListMLE失败
- 21:00 - Margin Ranking训练中...

**2026-10-03（明天）**
- 观察Margin Ranking结果
- 检查hybrid自动运行效果
- 根据结果决定下一步

---

**假期进度**: Day 1/5完成

**风险评估**: 低（hybrid已上线，v14是额外优化）

**当前状态**: Margin Ranking训练中，等待结果
