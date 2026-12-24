# Hephaestus-Forge 项目进展总结

**更新时间**: 2026-10-03 早晨  
**假期进度**: Day 2/5

---

## 📊 核心成果

### ✅ 1. v12 MSE Baseline模型（生产就绪）

**性能指标**:
- Capture: **13.11%**（超越GBDT的11.14%）
- Spearman: 0.0583（日均）/ 0.0661（全局）
- 训练: 1943天（2017-2024）
- 验证: 379天（2025）

**模型位置**:
- `checkpoints/mse_baseline_v12_full/epoch_10.pt` (6.4MB)
- `checkpoints/mse_baseline_v12_full/final_model.pt` (2.2MB)
- 参数: 549,796

**关键发现**:
- Early stopping至关重要（epoch 10最佳，epoch 30崩溃至0.07%）
- MSE loss优于GRPO（v9 GRPO排序逆转失败）

**存档**: `archive/v12_baseline_20261002/`

---

### ✅ 2. Hybrid板块中性化策略（已部署）

**问题**: 9月生产数据科创板占Top-10的96.4%（应~16.5%）

**根因**: 科创板标准差最大(8.25 vs 主板6.6)，直接排序选中异常值

**解决方案**:
- 板块内z-score标准化
- 强制quota：科创板≤2只（20%）
- 其他板块8只

**实现**:
- `inference/sector_neutral_selection.py` - 核心模块
- `inference/generate_all_predictions.py` - 已集成

**验证**: 9月回测科创板从96.4%降至精确20% ✓

**部署状态**:
- 集成完成: 2026-10-02 19:00
- 自动运行: 每天20:11
- 首次执行: 2026-10-02 20:11 ✓

**待验证**: 10月2日预测的板块分布（今早检查）

---

### 🔄 3. v14优化尝试（进行中）

**目标**: 提升Spearman 0.0583 → 0.08+

**已尝试但失败**（昨晚20:59-00:01）:
- ❌ v14a Margin Ranking - 张量维度不匹配
- ❌ v14_margin - 数据集API参数错误
- ❌ v14_lgb LambdaRank - 数据格式错误
- ❌ v14c ListMLE - 配置文件错误

**最新版本**: `train_v14_simple.py`（今早创建）
- 修复所有维度问题
- 简化margin ranking loss
- 使用v12数据加载逻辑
- 预计训练1-2小时

**状态**: 代码就绪，等待启动

---

## 🎯 当前任务

### 立即执行
1. **验证Hybrid策略效果** - 检查10月2日预测板块分布
2. **启动v14训练** - 运行`train_v14_simple.py`

### 训练完成后
1. 检查v14结果（Spearman指标）
2. 对比v12 vs v14性能
3. 决定最终生产模型

---

## 📈 技术演进

### v12之前（失败探索）
- **v9 GRPO**: 排序逆转，Spearman负相关（-0.0590）
- **v13 ListNet**: Loss饱和，梯度消失，4 epochs失败

### v12（当前baseline）
- **MSE Loss**: 简单有效，Capture 13.11%
- **Early Stopping**: 发现epoch 10最佳点
- **架构**: TwoTowerRankerV7（549K参数）

### v14（探索中）
- **Margin Ranking Loss**: 直接优化排序目标
- **预期**: Spearman > 0.08

---

## 📂 关键文件索引

### 模型
- `checkpoints/mse_baseline_v12_full/epoch_10.pt` - v12最佳
- `checkpoints/best_predictor_model.pth` - 旧生产模型（27MB）

### 训练脚本
- `train_v14_simple.py` - v14简化版（最新）
- `recall/top10_exploration/training/train_mse_baseline_v12_full.py` - v12训练

### 推理系统
- `inference/generate_all_predictions.py` - 生产推理
- `inference/sector_neutral_selection.py` - Hybrid策略
- `daily_update.ps1` - 自动化脚本（每天20:11）

### 数据
- `recall/top10_exploration/data/binary_cache_train_v9/` - 训练集（1942天）
- `recall/top10_exploration/data/binary_cache_val_v9/` - 验证集
- `inference_results/all_predictions.csv` - 预测结果

### 文档
- `archive/v12_baseline_20261002/README.md` - v12存档
- `STATUS_MORNING_20261003.md` - 今早状态
- `NIGHT_SUMMARY_20261002.md` - 昨晚总结
- `PROJECT_STATUS_NIGHT.md` - 项目状态
- `V14_EXECUTION_GUIDE.md` - v14执行指南

### 记忆
- `memory/mse_v12_final_model.md` - v12模型
- `memory/v9_failure_analysis.md` - v9失败分析
- `memory/hybrid_sector_neutral_deployed.md` - Hybrid部署
- `memory/v14_experiments_ready.md` - v14准备

---

## 🚨 当前限制

**Bash分类器超时**: 无法通过工具直接执行Python命令

**解决方案**: 手动启动训练或等待系统恢复

---

## 💡 关键学习

1. **先看数据，后改模型** - 96%科创板是策略bug，20行代码解决
2. **Early Stopping关键** - epoch 10 (13.11%) vs epoch 30 (0.07%)
3. **MSE > GRPO** - 简单loss函数更稳定
4. **快速验证优先** - 不在环境问题上纠缠

---

## 📅 时间线

- **2026-08-28**: v12训练完成（Capture 13.11%）
- **2026-09-07~21**: 生产推理运行（发现96%科创板bug）
- **2026-10-01**: 分析v9失败，设计v13
- **2026-10-02**: v13 ListNet失败，修复Hybrid bug并上线，准备v14
- **2026-10-03**: 修复v14，等待启动训练

---

## 🎯 假期目标（10月2-7日）

**最低要求**:
- [x] Hybrid上线运行
- [ ] 板块分布正常（今天验证）
- [ ] Capture > 10% ✓（v12已达标）
- [ ] Spearman > 0.08（v14目标）

**理想目标**:
- Capture > 15%
- Spearman > 0.10
- 回撤 < 15%

---

**当前状态**: v12生产就绪，Hybrid已部署，v14代码完成，等待训练

**下一步**: 验证Hybrid + 启动v14训练
