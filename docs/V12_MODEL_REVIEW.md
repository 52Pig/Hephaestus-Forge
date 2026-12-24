# MSE Baseline v12 模型复盘

## 📊 核心指标

**验证集表现（379天，2025-01-02 到 2025-07-28）**
- **Avg Capture**: 13.11% （超越GBDT baseline的11.14%）
- **Avg Daily Spearman**: 0.0583
- **Overall Spearman**: 0.0661
- **Sharpe Ratio**: 0.323
- **最大回撤**: -17.26%
- **胜率**: 53.17%

**训练数据**
- 训练集：1943天（2017-01-03 到 2024-12-31），657万样本
- 验证集：379天（2025年），96万样本
- 训练时长：203.7分钟（10 epochs）

## ✅ 成功之处

1. **架构验证**: TwoTowerRankerV7双塔架构证明有效
2. **MSE Loss有效**: 简单的回归目标优于复杂的GRPO强化学习
3. **Early Stopping重要**: epoch 10是最优点，继续训练反而过拟合（epoch 30降至0.07% Capture）
4. **超越GBDT**: 首次在深度学习模型上突破传统GBDT baseline

## ❌ 主要缺陷

### 1. **排序能力偏弱**
- Overall Spearman仅0.0661，排序相关性较低
- Top-10选股依赖模型输出的绝对值大小，而非相对排序
- **根因**: MSE Loss优化的是预测值与真实值的差距，而非排序质量

### 2. **数据时间窗口问题**
- 训练数据止于2024年底，验证集是2025年
- 生产环境已到2026年10月，**存在1年以上的时间gap**
- 市场regime可能已变化（政策、宏观环境、板块轮动）

### 3. **特征工程不足**
- 当前特征主要是价格、量能、技术指标
- **缺失重要特征**:
  - 基本面数据（PE/PB/ROE/营收增长）
  - 资金流向（北向资金、主力净流入）
  - 情绪指标（换手率、振幅、成交额占比）
  - 宏观因子（行业景气度、利率、汇率）
  - 分析师一致预期

### 4. **标签设计简单**
- 当前标签是未来N日收益率的简单平均
- 未考虑：
  - 风险调整后收益（Sharpe）
  - 流动性约束（日均成交额）
  - 极端值处理（涨跌停、停牌）
  - 多时间尺度（短期vs中期收益）

### 5. **模型容量偏小**
- 参数量仅54.9万
- Hidden dimension 256可能不足以捕捉复杂市场动态
- **对比**: GPT-2 small就有1.17亿参数

### 6. **训练策略保守**
- 仅10 epochs，未尝试：
  - Learning rate warmup + cosine decay
  - Gradient accumulation（增大有效batch size）
  - Weight decay调优
  - Dropout rate sweep

### 7. **评估指标单一**
- 主要看Capture和Spearman
- **缺失**:
  - IC（信息系数）和IC_IR
  - 分板块表现（主板/创业板/科创板）
  - 市值分层分析（大盘/中盘/小盘）
  - 牛熊市场适应性

### 8. **BERT依赖未解决**
- 推理流程依赖BERT模型文件（1.5GB+）
- 当前BERT路径缺失，无法运行完整选股
- **问题**: 文本embedding对选股的增益未验证

## 🎯 下一期改进方向

### Priority 1: 数据层改进

#### 1.1 **扩展训练数据到2026年**
```python
# 目标
训练集: 2017-2026年（9年，~2200天）
验证集: 2026年6-9月（最近4个月）
测试集: 2026年10月（out-of-time）
```

#### 1.2 **增强特征工程**
```python
# 新增特征类别
基本面特征 (10-15维):
  - PE/PB/PS（相对行业分位数）
  - ROE/ROA/毛利率
  - 营收/利润同比增速
  - 资产负债率

资金流特征 (8-10维):
  - 北向资金5日净流入
  - 主力净流入占比
  - 大单/中单/小单分布
  - 融资融券余额变化

情绪特征 (6-8维):
  - 换手率（绝对值+行业相对）
  - 振幅
  - 涨停次数（近20日）
  - 成交额排名分位数

宏观因子 (5-6维):
  - 行业景气度指数
  - 10年期国债收益率
  - 人民币汇率
  - 市场整体估值水平
```

#### 1.3 **改进标签设计**
```python
# 多目标标签
Label = {
    'return': 未来N日收益,
    'sharpe': 收益/波动率,
    'max_drawdown': 期间最大回撤,
    'liquidity': 可交易性评分（成交额、换手率）,
    'win_rate': 上涨概率（二分类）
}

# 多时间尺度
短期: 5日收益
中期: 20日收益
长期: 60日收益
```

### Priority 2: 模型架构优化

#### 2.1 **增大模型容量**
```python
# 当前 vs 目标
当前: hidden_dim=256, num_layers=3, params=54.9万
目标: hidden_dim=512, num_layers=6, params=200-300万

# 添加更深的塔
stock_tower = [
    EmbeddingLayer(512),
    TransformerEncoder(6层, 512d, 8头),
    ProjectionHead(512 -> 256)
]
```

#### 2.2 **引入Ranking Loss**
```python
# MSE Loss -> Pairwise Ranking Loss
# ListNet / LambdaRank / ApproxNDCG

from torch import nn

class ListNetLoss(nn.Module):
    """优化排序质量而非绝对值"""
    def forward(self, pred, target):
        pred_dist = F.softmax(pred / temperature, dim=-1)
        target_dist = F.softmax(target / temperature, dim=-1)
        return -torch.sum(target_dist * torch.log(pred_dist + 1e-10))
```

#### 2.3 **多任务学习**
```python
# 联合训练多个目标
loss = w1 * mse_loss(pred_return, true_return) \
     + w2 * ranking_loss(pred_rank, true_rank) \
     + w3 * classification_loss(pred_up, true_up)
```

### Priority 3: 训练策略升级

#### 3.1 **更激进的训练**
```python
# 训练配置
epochs: 30 -> 50
batch_size: 2048 -> 4096（用gradient accumulation）
learning_rate: 1e-4 -> 3e-4（warmup 5 epochs）
lr_schedule: step decay -> cosine annealing with restarts
weight_decay: 0.01 -> sweep [0.001, 0.01, 0.1]
dropout: 0.1 -> sweep [0.1, 0.2, 0.3]
```

#### 3.2 **更好的正则化**
```python
# 添加
- Label smoothing（标签平滑）
- Mixup augmentation（样本混合）
- Temporal cutout（随机mask部分时间步）
- Gradient clipping（梯度裁剪）
```

#### 3.3 **Ensemble策略**
```python
# 不是单模型，而是ensemble
方案1: 多checkpoint平均（epochs 8, 9, 10）
方案2: 多种架构ensemble（Transformer + GRU + MLP）
方案3: 多时间窗口ensemble（不同训练期）
```

### Priority 4: 评估体系完善

#### 4.1 **细分指标**
```python
# 分板块
for market in ['主板', '创业板', '科创板']:
    evaluate(market)

# 分市值
for cap in ['大盘股', '中盘股', '小盘股']:
    evaluate(cap)

# 分市场环境
for regime in ['牛市', '熊市', '震荡市']:
    evaluate(regime)
```

#### 4.2 **实盘模拟**
```python
# 回测要模拟真实交易
- 涨停板无法买入
- 跌停板无法卖出
- 滑点（0.2%）
- 交易成本（0.1%）
- 持仓限制（单票不超过10%）
```

### Priority 5: 工程优化

#### 5.1 **解决BERT依赖**
```python
# 选项1: 移除BERT，用可学习的embedding
# 选项2: 用轻量级模型替代（TinyBERT/DistilBERT）
# 选项3: 预计算BERT embedding，训练时直接加载
```

#### 5.2 **独立推理服务**
```python
# 当前问题：推理依赖旧模型best_predictor_model.pth
# 目标：建立v12独立推理流程

recall/top10_exploration/
├── export/
│   ├── run_v12_daily_picks.py  # ✓ 已创建
│   ├── v12_config.yaml          # TODO
│   └── deploy_to_production.sh  # TODO
```

## 🧹 目录清理计划

### 待删除文件（预计释放5-10GB）

#### 1. 过拟合的checkpoint（45MB）
```
checkpoints/mse_baseline_v12_extended/
├── epoch_11.pt ~ epoch_30.pt  # 全部删除
└── best_model.pt               # 删除（实际是epoch 15，性能差）
```

#### 2. 旧版训练日志（100-200MB）
```
*.log 文件（保留最近3个月）:
- train_v10_full*.log
- validate_v8*.log
- eval_v6_on_v7.log
- preprocess_train.log
- smallval_v2_run*.log
等等
```

#### 3. 临时诊断文件（10-50MB）
```
diag9.txt
1.txt, 2.txt, 3.txt, 4.txt, 5.txt
debug_*.py
gpu_monitor*.log
```

#### 4. 旧版checkpoint（可能数GB）
```
checkpoints/20260227/  # 2月训练的旧模型
output_efficient*/     # 中间输出目录
output_predictor/      # 旧的predictor输出
```

#### 5. 冗余数据缓存（视情况）
```
recall/top10_exploration/data/binary_cache_val_dir/  # 如果不再使用
data/temp*/                               # 临时文件
```

## 📋 下一期路线图

### Phase 1: 数据升级（2周）
- [ ] 补全2025-2026年全量数据
- [ ] 接入基本面数据源
- [ ] 接入资金流数据源
- [ ] 重构特征工程pipeline

### Phase 2: 模型迭代（3周）
- [ ] v13: 增大模型容量 + Ranking Loss
- [ ] v14: 多任务学习 + 多时间尺度
- [ ] v15: Ensemble多个v13/v14

### Phase 3: 评估完善（1周）
- [ ] 建立完整评估体系
- [ ] 分板块/市值/市场环境分析
- [ ] 实盘模拟回测

### Phase 4: 生产部署（1周）
- [ ] 解决BERT依赖
- [ ] 建立独立推理服务
- [ ] 替换现有best_predictor_model.pth

**总预计**: 7周完成v13-v15迭代并上线

## 💡 关键教训

1. **Early Stopping至关重要**: 过拟合来得很快，epoch 10已是最优
2. **GRPO不适合这个任务**: 排序逆转问题说明RL目标设计很难
3. **MSE Loss是好的baseline**: 简单但有效
4. **数据>模型**: 更多更好的特征比更大的模型更重要
5. **时间gap是大敌**: 训练数据必须足够新鲜

---
**文档创建时间**: 2026-10-02
**模型版本**: MSE Baseline v12
**最佳checkpoint**: epoch_10.pt (Capture 13.11%)
