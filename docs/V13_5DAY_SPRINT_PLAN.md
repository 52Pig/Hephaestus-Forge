# v13假期冲刺计划：5天做出可实盘模型

**制定时间**: 2026-10-02  
**截止时间**: 2026-10-07（假期结束）  
**目标**: Capture > 14%，**Overall Spearman > 0.10**（排序能力可用）

---

## ⚠️ v12为什么不可实盘？

**致命问题**: Overall Spearman = 0.0661
- 意味着模型排序与真实收益相关性仅6.6%
- **随机排序的期望Spearman是0**，v12仅略优于随机
- Capture 13.11%可能是靠少数极端值撑起来的
- **实盘风险**: 选出的Top-10不稳定，换手率可能很高

**可实盘的最低标准**:
- Overall Spearman > 0.10（至少10%相关性）
- Avg Daily Spearman > 0.08
- 分位数稳定性（Top-10应该集中在高收益分位数）

---

## 🚀 5天极速方案

### Day 1 (10月2日，今天): ListNet Loss + 快速验证
**目标**: 用最小改动验证Ranking Loss的有效性

#### 行动计划
1. **复制v12训练脚本**，改名`train_v13_listnet_fast.py`
2. **只改Loss函数**: MSE → ListNet
3. **压缩训练**: 10 epochs（每个epoch ~20分钟，总计3.5小时）
4. **快速验证**: 如果epoch 5-10的Spearman > 0.08，继续；否则调整

```python
# 核心改动
class ListNetLoss(nn.Module):
    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, pred, target):
        # 转换为概率分布
        pred_dist = F.softmax(pred / self.temperature, dim=-1)
        target_dist = F.softmax(target / self.temperature, dim=-1)
        
        # Cross-entropy
        loss = -torch.sum(target_dist * torch.log(pred_dist + 1e-10), dim=-1)
        return loss.mean()

# 训练循环
for epoch in range(10):
    for batch in train_loader:
        pred = model(batch)
        loss = listnet_loss(pred, batch['target'])  # 只改这一行
        loss.backward()
        optimizer.step()
```

**验收**: Spearman > 0.08，Capture > 13%

---

### Day 2 (10月3日): 混合Loss + 超参数调优
**目标**: 找到最佳Loss组合和温度参数

#### 行动计划
1. **测试3种Loss组合**（并行训练3个模型）:
   ```python
   # 方案A: 纯ListNet
   loss = listnet_loss(pred, target)
   
   # 方案B: MSE + ListNet
   loss = 0.3 * mse_loss(pred, target) + 0.7 * listnet_loss(pred, target)
   
   # 方案C: Pairwise Ranking
   loss = pairwise_ranking_loss(pred, target)
   ```

2. **温度参数sweep**: temperature ∈ {0.5, 1.0, 2.0}

3. **选出最优组合**（验证集Spearman最高）

**验收**: 找到Spearman > 0.09的配置

---

### Day 3 (10月4日): 多任务学习
**目标**: 加入辅助任务提升排序质量

#### 行动计划
1. **准备多时间尺度标签**:
   ```python
   # 在数据预处理中增加
   labels = {
       'return_5d': future_5d_return,   # 短期
       'return_20d': future_20d_return,  # 主任务
       'up_label': (future_20d_return > 0).float()  # 二分类
   }
   ```

2. **修改模型架构**:
   ```python
   class MultiTaskRankerV13(nn.Module):
       def __init__(self, cfg):
           super().__init__()
           self.encoder = TwoTowerRankerV7(cfg)  # 复用v12编码器
           
           # 多任务头
           self.return_20d_head = nn.Linear(512, 1)
           self.return_5d_head = nn.Linear(512, 1)
           self.up_prob_head = nn.Linear(512, 1)
       
       def forward(self, batch):
           emb = self.encoder.encode(batch)  # 共享编码
           return {
               'return_20d': self.return_20d_head(emb),
               'return_5d': self.return_5d_head(emb),
               'up_prob': torch.sigmoid(self.up_prob_head(emb))
           }
   
   # 多任务loss
   loss = (
       1.0 * best_listnet_loss(pred['return_20d'], target['return_20d']) +
       0.5 * mse_loss(pred['return_5d'], target['return_5d']) +
       0.3 * bce_loss(pred['up_prob'], target['up_label'])
   )
   ```

3. **训练15 epochs**（每个epoch 25分钟，总计6小时）

**验收**: Spearman > 0.10，Capture > 14%

---

### Day 4 (10月5日): Ensemble + 稳健性测试
**目标**: 通过ensemble提升稳定性

#### 行动计划
1. **训练3个模型**（不同随机种子）:
   ```python
   for seed in [42, 123, 456]:
       set_seed(seed)
       model = MultiTaskRankerV13(cfg)
       train(model, ...)
   ```

2. **Ensemble策略**:
   ```python
   # 简单平均
   def ensemble_predict(models, batch):
       preds = [m(batch)['return_20d'] for m in models]
       return torch.stack(preds).mean(dim=0)
   ```

3. **稳健性测试**（关键！）:
   ```python
   # 按月份评估
   for month in validation_months:
       spearman = evaluate_month(month)
       print(f"{month}: Spearman={spearman:.4f}")
   
   # 检查最差月份
   worst_month_spearman = min(monthly_spearman)
   if worst_month_spearman < 0.05:
       print("⚠️ 某些月份表现极差，不可实盘")
   ```

4. **分位数检验**:
   ```python
   # Top-10应该集中在高收益分位数
   def check_top10_concentration(pred, target):
       top10_idx = torch.topk(pred, k=10).indices
       top10_target = target[top10_idx]
       
       # 计算Top-10在全市场收益分位数
       percentiles = [torch.sum(target < t).item() / len(target) 
                     for t in top10_target]
       
       avg_percentile = np.mean(percentiles)
       print(f"Top-10平均分位数: {avg_percentile:.2%}")
       
       if avg_percentile < 0.70:
           print("⚠️ Top-10未集中在高收益区，不可实盘")
       
       return avg_percentile > 0.70
   ```

**验收**: 
- Spearman > 0.10
- 所有月份Spearman > 0.05
- Top-10平均分位数 > 70%

---

### Day 5 (10月6日): 实盘模拟 + 部署准备
**目标**: 完整回测，确认可实盘

#### 行动计划
1. **完整回测**（模拟真实交易约束）:
   ```python
   def realistic_backtest(model, test_data):
       portfolio = []
       for day in test_data:
           # 预测
           scores = model.predict(day['stocks'])
           
           # 过滤不可交易股票
           tradable = filter_tradable(day['stocks'])  # 剔除涨停、停牌
           tradable_scores = scores[tradable]
           
           # 选Top-10
           top10 = torch.topk(tradable_scores, k=10).indices
           
           # 检查流动性
           if not check_liquidity(top10, min_volume=1e7):
               print(f"⚠️ {day['date']}: 流动性不足")
               continue
           
           # 持仓N天
           returns = hold_and_evaluate(top10, holding_period=20)
           portfolio.append(returns)
       
       # 计算实盘指标
       total_return = compute_total_return(portfolio)
       sharpe = compute_sharpe(portfolio)
       max_dd = compute_max_drawdown(portfolio)
       turnover = compute_turnover(portfolio)
       
       return {
           'total_return': total_return,
           'sharpe': sharpe,
           'max_dd': max_dd,
           'turnover': turnover
       }
   ```

2. **关键检查项**:
   - ✅ 所有选股日期都有10只可交易股票
   - ✅ 换手率 < 50%（控制交易成本）
   - ✅ 最大回撤 < 20%
   - ✅ Sharpe > 0.4
   - ✅ 月度胜率 > 60%

3. **创建推理服务**:
   ```python
   # recall/top10_exploration/export/run_v13_production.py
   class V13ProductionService:
       def __init__(self, model_path, cfg_path):
           self.model = self.load_model(model_path, cfg_path)
           self.model.eval()
       
       def daily_picks(self, date, top_k=10):
           """每日选股接口"""
           # 获取当日可交易股票池
           universe = get_tradable_universe(date)
           
           # 构建特征
           features = build_features(universe, date)
           
           # 预测
           with torch.no_grad():
               scores = self.model(features)['return_20d']
           
           # 选Top-K
           top_idx = torch.topk(scores, k=top_k).indices
           picks = [universe[i] for i in top_idx]
           
           # 返回结果
           return {
               'date': date,
               'picks': picks,
               'scores': scores[top_idx].tolist(),
               'model_version': 'v13_multitask_ensemble'
           }
   ```

4. **文档和部署指南**:
   ```markdown
   # V13生产部署指南
   
   ## 模型文件
   - checkpoints/v13_multitask_ensemble/model.pt
   - config_v13.yaml
   
   ## 每日运行
   python recall/top10_exploration/export/run_v13_production.py --date 20261007
   
   ## 监控指标
   - 每日检查选股数量（应为10只）
   - 每周检查Spearman（应>0.08）
   - 每月检查Capture（应>1%）
   ```

**验收**: 
- ✅ 完整回测通过所有检查项
- ✅ 推理服务可用
- ✅ 文档完整

---

### Day 6 (10月7日，假期最后一天): 备用时间
**用途**: 修复Day 1-5发现的问题，或进一步优化

---

## 📊 预期最终效果（可实盘标准）

| 指标 | v12 | v13目标 | 是否可实盘 |
|-----|-----|---------|-----------|
| Avg Capture | 13.11% | **14.0%+** | ✅ |
| Overall Spearman | 0.0661 | **0.10+** | ✅ 关键 |
| Avg Daily Spearman | 0.0583 | **0.085+** | ✅ |
| 最差月份Spearman | 未知 | **>0.05** | ✅ 稳健性 |
| Top-10分位数 | 未知 | **>70%** | ✅ 集中度 |
| 换手率 | 未知 | **<50%** | ✅ 交易成本 |
| Sharpe Ratio | 0.323 | **>0.40** | ✅ |
| Max Drawdown | -17.26% | **<-20%** | ✅ |

---

## ⚠️ 风险预案

### 风险1: ListNet Loss效果不佳（Day 1失败）
**Plan B**: 立即切换到Pairwise Ranking Loss
```python
class PairwiseRankingLoss(nn.Module):
    def forward(self, pred, target):
        # 生成正负样本对
        n = len(pred)
        i, j = torch.triu_indices(n, n, offset=1)
        
        # target[i] > target[j] 的对
        mask = (target[i] - target[j] > 0).float()
        
        # Hinge loss
        loss = F.relu(0.1 - (pred[i] - pred[j])) * mask
        return loss.mean()
```

### 风险2: 多任务学习不收敛（Day 3失败）
**Plan B**: 放弃多任务，专注于单任务ListNet + 更大batch size

### 风险3: 所有方法都失败
**Plan B**: 回到v12，但用ensemble（多个随机种子）提升稳定性
- 预期提升有限，但至少可以稍微改善Spearman

---

## 💡 关键成功因素

1. **Day 1必须成功**: ListNet是核心，如果不work就没戏了
2. **持续监控Spearman**: 每个epoch都要打印，确保朝正确方向前进
3. **不过度优化**: 5天时间紧，选择"足够好"而非"最优"
4. **稳健性>极致性能**: 宁可Capture低一点，也要Spearman稳定
5. **实盘模拟必做**: 假期最后一天必须做完整回测，否则不敢上线

---

## 🎯 Day 1 今天的具体任务

### 立即开始（预计4小时完成）

1. **创建训练脚本** (30分钟)
   - 复制`train_mse_baseline_v12_full.py`
   - 改名`train_v13_listnet_fast.py`
   - 实现ListNetLoss类
   - 替换loss计算

2. **启动训练** (3.5小时后台运行)
   - 10 epochs
   - 验证集评估：Capture + Spearman
   - 每个epoch保存checkpoint

3. **实时监控** (训练期间)
   - 每个epoch看Spearman是否提升
   - 如果epoch 5还是<0.07，立即停止，切Plan B

4. **晚上评估** (30分钟)
   - 如果成功（Spearman>0.08），继续Day 2计划
   - 如果失败，连夜调整策略

---

**现在开始实施Day 1？**
