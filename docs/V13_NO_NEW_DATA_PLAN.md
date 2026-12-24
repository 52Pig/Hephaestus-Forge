# v13优化方案：无新数据条件下超越v12

**制定时间**: 2026-10-02  
**目标**: 在相同数据（2017-2024训练，2025验证）条件下，超越v12的13.11% Capture  
**约束**: 不使用新的外部数据源

---

## 🎯 核心策略：从数据挖掘转向模型优化

既然没有新数据，我们需要：
1. **更深地利用现有数据**（数据增强、多任务学习）
2. **优化模型架构**（提升表达能力和排序能力）
3. **改进训练策略**（更好的优化方法）
4. **Ensemble集成**（组合多个弱模型）

---

## 📋 v13优化路线图

### Priority 1: 改进Loss函数 🔥🔥🔥
**预期提升**: +2-3% Capture

#### 问题诊断
v12的核心问题是**排序能力弱**：
- Overall Spearman仅0.0661
- MSE Loss优化的是"预测准确性"，而非"排序质量"
- Top-10选股需要的是**相对排序**，不是绝对值

#### 解决方案：引入Ranking Loss

##### 方案1: ListNet Loss (推荐)
```python
import torch
import torch.nn.functional as F

class ListNetLoss(nn.Module):
    """
    ListNet: 优化排序分布的交叉熵
    - 将预测值和真实值都转换为概率分布
    - 最小化两个分布的KL散度
    """
    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, pred, target):
        """
        Args:
            pred: [batch_size, num_stocks] 预测分数
            target: [batch_size, num_stocks] 真实收益率
        """
        # 转换为概率分布
        pred_dist = F.softmax(pred / self.temperature, dim=-1)
        target_dist = F.softmax(target / self.temperature, dim=-1)
        
        # Cross-entropy loss
        loss = -torch.sum(target_dist * torch.log(pred_dist + 1e-10), dim=-1)
        return loss.mean()

# 训练时结合MSE和ListNet
loss = 0.3 * mse_loss(pred, target) + 0.7 * listnet_loss(pred, target)
```

**优势**:
- 直接优化排序质量
- 可微分，易于训练
- Temperature可以控制分布平滑度

##### 方案2: Pairwise Ranking Loss
```python
class PairwiseRankingLoss(nn.Module):
    """
    Pairwise: 对于每对股票，确保高收益>低收益
    """
    def __init__(self, margin=0.1):
        super().__init__()
        self.margin = margin
    
    def forward(self, pred, target):
        # 生成所有配对
        n = pred.size(0)
        pred_diff = pred.unsqueeze(1) - pred.unsqueeze(0)  # [n, n]
        target_diff = target.unsqueeze(1) - target.unsqueeze(0)  # [n, n]
        
        # 只保留target_diff > 0的对（i收益>j收益）
        mask = (target_diff > 0).float()
        
        # Hinge loss: max(0, margin - pred_diff)
        loss = F.relu(self.margin - pred_diff) * mask
        
        return loss.sum() / (mask.sum() + 1e-10)
```

##### 方案3: LambdaRank (最强，但复杂)
```python
# 基于NDCG@10优化，直接针对Top-K排序
# 实现较复杂，可作为v14的方向
```

**推荐**: 先用ListNet（方案1），它在信息检索领域证明有效且易实现。

---

### Priority 2: 多任务学习 🔥🔥
**预期提升**: +1-2% Capture

#### 核心思想
不只预测"未来20日平均收益"，同时预测：
1. **短期收益**（5日）
2. **中期收益**（20日，主任务）
3. **上涨概率**（二分类）
4. **波动率**（风险控制）

#### 实现方案
```python
class MultiTaskRankerV13(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # 共享的双塔编码器
        self.stock_tower = StockTower(cfg)
        self.market_tower = MarketTower(cfg)
        
        # 多个任务头
        self.return_20d_head = nn.Linear(512, 1)  # 主任务
        self.return_5d_head = nn.Linear(512, 1)   # 短期
        self.up_prob_head = nn.Linear(512, 1)     # 分类
        self.volatility_head = nn.Linear(512, 1)  # 波动率
        
    def forward(self, batch):
        # 编码
        stock_emb = self.stock_tower(batch['stock_features'])
        market_emb = self.market_tower(batch['market_features'])
        combined = torch.cat([stock_emb, market_emb], dim=-1)
        
        # 多任务输出
        return {
            'return_20d': self.return_20d_head(combined),
            'return_5d': self.return_5d_head(combined),
            'up_prob': torch.sigmoid(self.up_prob_head(combined)),
            'volatility': self.volatility_head(combined)
        }

# 多任务loss
loss = (
    1.0 * listnet_loss(pred['return_20d'], target['return_20d']) +  # 主任务
    0.5 * mse_loss(pred['return_5d'], target['return_5d']) +        # 短期辅助
    0.3 * bce_loss(pred['up_prob'], target['up_label']) +           # 分类辅助
    0.2 * mse_loss(pred['volatility'], target['volatility'])        # 风险辅助
)
```

**优势**:
- 多任务共享表征，提升泛化能力
- 短期信号可以辅助中期预测
- 分类任务提供不同视角的监督信号

---

### Priority 3: 增大模型容量 🔥🔥
**预期提升**: +1-1.5% Capture

#### 当前问题
v12参数量仅54.9万，可能不足以捕捉复杂的市场动态。

#### 扩容方案
```python
# v12配置
hidden_dim = 256
num_layers = 3
num_heads = 4
params = 549,796

# v13配置（目标200-300万参数）
hidden_dim = 512        # 256 -> 512
num_layers = 6          # 3 -> 6
num_heads = 8           # 4 -> 8
feedforward_dim = 2048  # 1024 -> 2048

# 预计参数量: ~250万
```

**注意**:
- 更大模型需要更强的正则化（dropout, weight decay）
- 训练时间会增加2-3倍
- 需要确保不过拟合（Early Stopping仍然重要）

---

### Priority 4: 数据增强 🔥
**预期提升**: +0.5-1% Capture

#### 方案1: Temporal Mixup
```python
def temporal_mixup(batch1, batch2, alpha=0.2):
    """
    混合两个不同时间段的样本
    增强模型对不同市场regime的适应性
    """
    lam = np.random.beta(alpha, alpha)
    
    mixed_features = lam * batch1['features'] + (1 - lam) * batch2['features']
    mixed_target = lam * batch1['target'] + (1 - lam) * batch2['target']
    
    return {'features': mixed_features, 'target': mixed_target}
```

#### 方案2: Feature Dropout
```python
def feature_dropout(features, drop_rate=0.1):
    """
    随机mask掉部分特征
    增强模型鲁棒性
    """
    mask = torch.rand_like(features) > drop_rate
    return features * mask
```

#### 方案3: Temporal Cutout
```python
def temporal_cutout(seq_features, max_len=5):
    """
    随机mask时间序列中的一段
    类似于CV中的Cutout
    """
    seq_len = seq_features.size(1)
    cut_len = random.randint(1, max_len)
    start = random.randint(0, seq_len - cut_len)
    
    seq_features[:, start:start+cut_len, :] = 0
    return seq_features
```

---

### Priority 5: 更好的训练策略 🔥
**预期提升**: +0.5-1% Capture

#### 5.1 学习率调度优化
```python
# v12: 固定lr=1e-4
# v13: Cosine Annealing with Warmup + Restarts

from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

# Warmup 5 epochs, 然后cosine decay
scheduler = CosineAnnealingWarmRestarts(
    optimizer,
    T_0=10,      # 每10 epochs重启一次
    T_mult=2,    # 重启周期翻倍
    eta_min=1e-6 # 最小学习率
)

# 训练循环
for epoch in range(50):
    if epoch < 5:  # Warmup
        lr = 3e-4 * (epoch + 1) / 5
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
    else:
        scheduler.step()
```

#### 5.2 Gradient Accumulation（模拟更大batch）
```python
# v12: batch_size=2048
# v13: 有效batch_size=8192（通过4次accumulation）

accumulation_steps = 4
optimizer.zero_grad()

for i, batch in enumerate(train_loader):
    loss = model(batch) / accumulation_steps
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
```

#### 5.3 更激进的正则化
```python
# Dropout sweep
dropout_rate = 0.2  # v12用的0.1

# Weight decay
weight_decay = 0.05  # v12用的0.01

# Label Smoothing
def label_smoothing(target, smoothing=0.1):
    """
    软化标签，防止过拟合
    """
    n_classes = target.size(-1)
    target = target * (1 - smoothing) + smoothing / n_classes
    return target
```

---

### Priority 6: Ensemble集成 🔥🔥🔥
**预期提升**: +1-2% Capture

#### 为什么Ensemble有效？
- 单模型可能在某些市场环境下失效
- 多个模型可以互补，降低方差
- Kaggle/竞赛中Ensemble几乎是标配

#### 方案1: 多Checkpoint平均
```python
# 加载最后N个epoch的模型
checkpoints = [
    load_checkpoint('epoch_8.pt'),
    load_checkpoint('epoch_9.pt'),
    load_checkpoint('epoch_10.pt'),
]

# 推理时平均
predictions = []
for ckpt in checkpoints:
    model.load_state_dict(ckpt['model_state_dict'])
    pred = model(batch)
    predictions.append(pred)

ensemble_pred = torch.stack(predictions).mean(dim=0)
```

#### 方案2: 多种架构Ensemble
```python
# 训练3个不同架构
models = [
    TwoTowerRankerV13(cfg),           # Transformer-based
    GRURankerV13(cfg),                # RNN-based
    MLPRankerV13(cfg),                # 纯MLP
]

# Ensemble权重可以在验证集上学到
ensemble_weights = [0.5, 0.3, 0.2]  # 或者用验证集优化

final_pred = sum(w * m(batch) for w, m in zip(ensemble_weights, models))
```

#### 方案3: Stacking（元学习）
```python
# Level 1: 多个基础模型
base_models = [model1, model2, model3]
base_preds = [m(batch) for m in base_models]

# Level 2: 元模型学习如何组合
meta_features = torch.cat(base_preds, dim=-1)
meta_model = nn.Linear(len(base_models), 1)
final_pred = meta_model(meta_features)
```

---

### Priority 7: 改进特征利用 🔥
**预期提升**: +0.5-1% Capture

虽然不能引入新数据源，但可以**更好地利用现有特征**。

#### 7.1 时间序列建模增强
```python
# v12: 简单的Transformer Encoder
# v13: 加入时间位置编码

class TemporalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=60):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * 
                            -(math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # x: [batch, seq_len, d_model]
        return x + self.pe[:x.size(1)]
```

#### 7.2 特征交叉
```python
# 显式建模特征交互
class FeatureCrossLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.W = nn.Linear(dim, dim)
    
    def forward(self, x0, x):
        # x0: 原始特征, x: 当前层特征
        # 交叉: x0 * W(x)
        return x0 * self.W(x) + x
```

#### 7.3 注意力机制增强
```python
# 加入跨市场注意力：让每只股票关注全市场信号
class CrossMarketAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, num_heads=8)
    
    def forward(self, stock_features, market_features):
        # stock作为query，market作为key/value
        attended, _ = self.attention(
            query=stock_features,
            key=market_features,
            value=market_features
        )
        return attended + stock_features  # 残差连接
```

---

### Priority 8: 优化评估和选择 🔥
**预期提升**: +0.5% Capture（通过更好的checkpoint选择）

#### 8.1 更细粒度的验证
```python
# v12: 整个验证集一起评估
# v13: 分月份评估，选择在所有月份都稳定的模型

def validate_by_month(model, val_loader):
    results_by_month = defaultdict(list)
    
    for batch in val_loader:
        pred = model(batch)
        month = batch['date'].strftime('%Y%m')
        
        capture = compute_capture(pred, batch['target'])
        results_by_month[month].append(capture)
    
    # 选择min(monthly_capture)最高的模型（最差月份表现）
    worst_month_perf = {m: min(scores) for m, scores in results_by_month.items()}
    return min(worst_month_perf.values())  # 最差的最好

# 这样选出的模型更稳健
```

#### 8.2 多指标综合评分
```python
# 不只看Capture，综合多个指标
def composite_score(capture, spearman, sharpe, max_dd, win_rate):
    score = (
        0.4 * normalize(capture) +      # 收益最重要
        0.2 * normalize(spearman) +     # 排序质量
        0.2 * normalize(sharpe) +       # 风险调整收益
        0.1 * normalize(-max_dd) +      # 回撤控制
        0.1 * normalize(win_rate)       # 胜率
    )
    return score
```

---

## 🚀 v13实施计划

### Phase 1: 快速原型（1周）
**目标**: 验证ListNet Loss的有效性

```python
# 最小改动：只改Loss函数
# train_mse_v13_listnet.py

# 在v12基础上，loss从MSE改为ListNet
loss = ListNetLoss(temperature=1.0)

# 其他超参数完全相同
# 训练10 epochs，看Capture能否超过13.11%
```

**验收标准**: Capture > 13.5% (+0.4%)

---

### Phase 2: 多任务学习（1周）
**目标**: 加入辅助任务

```python
# train_multitask_v13.py
# 增加return_5d, up_prob两个辅助任务
# 主任务仍是return_20d
```

**验收标准**: Capture > 14.0% (+0.9%)

---

### Phase 3: 增大模型+更好训练（2周）
**目标**: 扩容到250万参数，优化训练策略

```python
# train_large_v13.py
# hidden_dim=512, num_layers=6
# Cosine Annealing + Warmup
# Gradient Accumulation (batch=8192)
# 训练30-50 epochs（Early Stopping）
```

**验收标准**: Capture > 14.5% (+1.4%)

---

### Phase 4: Ensemble集成（1周）
**目标**: 组合多个模型

```python
# ensemble_v13.py
# 方案1: 多checkpoint平均（epochs 8-10）
# 方案2: 多架构ensemble（Transformer + GRU + MLP）
```

**验收标准**: **Capture > 15.0% (+1.9%)**

---

## 📊 预期最终效果

| 指标 | v12 | v13目标 | 提升 |
|-----|-----|---------|------|
| Avg Capture | 13.11% | **15.0%+** | +1.9% |
| Overall Spearman | 0.0661 | **0.090+** | +36% |
| Sharpe Ratio | 0.323 | **0.40+** | +24% |
| Max Drawdown | -17.26% | **-15%以内** | 改善 |

---

## ⚠️ 风险和应对

### 风险1: 过拟合
**应对**: 
- 更强的正则化（dropout 0.2, weight decay 0.05）
- Early Stopping（验证集Capture不提升就停）
- 交叉验证（如果计算资源允许）

### 风险2: 训练不稳定
**应对**:
- Gradient clipping（max_norm=1.0）
- Learning rate warmup
- 更小的初始学习率

### 风险3: 提升不明显
**应对**:
- 逐个验证各优化点的效果
- 如果某个方向无效，快速放弃
- 优先投入到有效的方向

---

## 💡 关键洞察

1. **Loss函数是核心**: MSE优化准确性，Ranking Loss优化排序质量
2. **多任务学习类似于数据增强**: 一份数据，多个监督信号
3. **Ensemble几乎总是有效**: 即使单模型提升有限，ensemble也能再提升1-2%
4. **更大模型+更好训练>更多数据**: 在数据固定的情况下，这是唯一的路

---

## 🎯 成功标准

**v13必须满足**:
- ✅ Capture > 15.0%（超越v12至少1.9%）
- ✅ Spearman > 0.085（排序能力显著提升）
- ✅ 在验证集所有月份都优于v12（稳健性）
- ✅ 模型大小<50MB（部署约束）
- ✅ 推理速度<100ms/batch（实用性）

---

**下一步**: 实施Phase 1（ListNet Loss原型），1周内验证方向是否正确。

要我开始实现Phase 1吗？
