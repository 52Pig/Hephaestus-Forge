# v14实验备选方案：Multi-Horizon预测

## 背景

v12只预测T+2（2天收益率），可能错过不同时间尺度的alpha信号。

## 方案：Multi-Horizon预测

同时预测多个时间窗口，加权组合：
- T+2: 短期（2天）
- T+5: 中期（5天）
- T+10: 长期（10天）

## 实现

```python
class MultiHorizonRanker(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.base_tower = TwoTowerRankerV7(cfg)
        
        # 3个预测头
        self.head_2d = nn.Linear(hidden_dim, 1)
        self.head_5d = nn.Linear(hidden_dim, 1)
        self.head_10d = nn.Linear(hidden_dim, 1)
        
    def forward(self, batch):
        features = self.base_tower.get_features(batch)
        
        pred_2d = self.head_2d(features)
        pred_5d = self.head_5d(features)
        pred_10d = self.head_10d(features)
        
        return pred_2d, pred_5d, pred_10d

# 训练：multi-task learning
loss = 0.5 * mse(pred_2d, label_2d) + \
       0.3 * mse(pred_5d, label_5d) + \
       0.2 * mse(pred_10d, label_10d)

# 推理：加权组合
final_score = 0.5 * pred_2d + 0.3 * pred_5d + 0.2 * pred_10d
```

## 数据准备

需要生成T+5和T+10的labels：
```python
# 在预处理时
label_2d = (close_t2 - close_t0) / close_t0
label_5d = (close_t5 - close_t0) / close_t0
label_10d = (close_t10 - close_t0) / close_t0
```

## 优势

1. **捕获多尺度信号** - 不同频率的alpha
2. **更robust** - 不依赖单一窗口
3. **风险分散** - 不同持有期的组合

## 预期

Spearman > 0.08（多尺度信息互补）

## 实现成本

**中等**（3小时）：
- 需要修改数据预处理（生成T+5, T+10 labels）
- 修改模型架构（3个预测头）
- 修改训练循环（multi-task loss）

## 优先级

**备选方案#1** - 如果v14 Margin/分类/大模型都失败

## 状态

设计完成，待实现
