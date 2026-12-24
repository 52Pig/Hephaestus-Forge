# v13策略：实盘验证优先（跳出"训练模型"框架）

**核心洞察**：我们一直在优化2025年的回测指标，但现在是2026年10月。

---

## 🎯 新方案：先看实际表现，再决定优化方向

### Phase 1: 回测9月实盘表现（今晚，30分钟）

系统从9月9日到9月21日每天都在跑推理，生成了预测结果。

**问题**：
1. 这些预测用的是哪个模型？（27MB的best_predictor_model.pth）
2. 实际收益如何？
3. 如果换成v12模型（2.2MB），会更好还是更差？

```python
# 简单验证脚本
import pandas as pd

# 读取9月的预测
predictions = pd.read_csv('artifacts/inference_results/all_predictions.csv')

# 读取实际收益（从价格数据计算）
# 计算：
# - 按预测分数Top-10选股
# - 计算这些股票未来N日的实际收益
# - 对比v12模型的Top-10

# 输出：
# - 当前生产模型：9月平均收益 X%
# - v12模型（如果用）：9月平均收益 Y%
# - 差异：Y - X
```

**如果Y > X**：直接切换到v12，问题解决  
**如果Y ≈ X**：两个模型都不够好，需要找根本原因  
**如果Y < X**：v12在2026年退化了，需要找原因

---

### Phase 2: 根因分析（根据Phase 1结果）

**场景A：v12更好**
→ 立即上线v12，假期任务完成

**场景B：两个都不好（最可能）**
→ 问题不是"模型架构"，而是：
  - 特征过时？（2017-2024训练，2026使用）
  - 市场regime变化？（2026年是牛市/熊市/震荡？）
  - 数据质量问题？（特征计算bug，停牌/涨停处理）

**场景C：旧模型更好**
→ v12过拟合了2025年，泛化能力差

---

### Phase 3: 针对性优化（明天-后天）

**如果是特征问题**：
```python
# 检查训练集vs生产环境的特征分布
# 如果分布偏移严重（distribution shift），需要：
# 1. 重新normalize特征
# 2. 或者用2024-2025数据微调（fine-tune）
```

**如果是市场regime问题**：
```python
# 分析2026年9月的市场特征
# - 是否高波动？→ 需要降低动量因子权重
# - 是否板块轮动？→ 需要加入行业中性化
# - 是否题材炒作？→ 需要加入舆情/资金流特征
```

**如果是数据质量问题**：
```python
# 检查9月的预测
# - 是否选中了停牌股？
# - 是否选中了即将ST的股票？
# - 是否选中了流动性极差的股票？
# → 加强过滤规则
```

---

## 🚀 立即行动（今晚1小时）

### Step 1: 快速实盘回测脚本（30分钟）

```python
#!/usr/bin/env python3
"""
回测9月实盘表现
对比：当前生产模型 vs v12模型
"""

def backtest_september():
    # 1. 加载9月预测结果（当前生产模型）
    current_predictions = load_predictions('artifacts/inference_results/all_predictions.csv')
    
    # 2. 用v12重新预测9月
    v12_predictions = run_v12_on_september_data()
    
    # 3. 计算实际收益
    for date in september_dates:
        # 当前模型Top-10
        current_top10 = current_predictions[date].nlargest(10, 'score')
        current_return = calculate_actual_return(current_top10, date, holding_days=20)
        
        # v12模型Top-10
        v12_top10 = v12_predictions[date].nlargest(10, 'score')
        v12_return = calculate_actual_return(v12_top10, date, holding_days=20)
        
        print(f"{date}: Current={current_return:.2%}, v12={v12_return:.2%}")
    
    # 4. 汇总
    print(f"\n9月平均收益:")
    print(f"  当前模型: {mean(current_returns):.2%}")
    print(f"  v12模型:   {mean(v12_returns):.2%}")
    print(f"  差异:      {mean(v12_returns) - mean(current_returns):.2%}")
```

### Step 2: 特征分布检查（30分钟）

```python
def check_feature_drift():
    # 训练集特征分布（2017-2024）
    train_features = load_training_features()
    
    # 9月特征分布
    sept_features = load_september_features()
    
    # 对比
    for feat_name in feature_names:
        train_mean = train_features[feat_name].mean()
        sept_mean = sept_features[feat_name].mean()
        drift = abs(sept_mean - train_mean) / (train_mean + 1e-8)
        
        if drift > 0.5:  # 偏移超过50%
            print(f"⚠️  {feat_name}: 偏移 {drift:.1%}")
            print(f"    训练集均值: {train_mean:.4f}")
            print(f"    9月均值:    {sept_mean:.4f}")
```

---

## 💡 为什么这个方案更好？

1. **基于真实数据**：9月的实盘结果是ground truth
2. **快速验证**：1小时就能知道v12是否有用
3. **针对性优化**：找到真正的瓶颈（特征/数据/模型）
4. **避免过度优化**：不在2025年验证集上过拟合

---

## 🎲 预测

我的判断（70%概率）：
- **v12和当前模型在9月表现都不好**
- **根因是特征分布偏移**（训练2024，使用2026）
- **解决方案不是换Loss，而是用2025-2026数据微调**

如果这个判断正确，那么：
- ListNet/Ensemble/大模型都是错误方向
- 正确方向是：用最新数据（2025-2026年9月）做增量训练
- 10 epochs x 2年数据 = 今晚就能完成

---

## ⏰ 时间分配（假期剩余4天）

**今晚（10月2日）**：
- ✅ Phase 1实盘回测（1小时）
- ✅ Phase 2根因分析（1小时）

**明天（10月3日）**：
- 针对性优化（根据今晚结论）
- 如果是数据问题 → 获取最新数据，增量训练
- 如果是特征问题 → 修复特征计算，重新训练
- 如果是过滤问题 → 加强过滤规则

**10月4-5日**：
- 完整回测
- 上线验证

**10月6-7日**：
- Buffer时间

---

**下一步：你同意这个方向吗？还是有其他想法？**
