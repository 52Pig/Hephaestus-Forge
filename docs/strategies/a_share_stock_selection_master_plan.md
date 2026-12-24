# A股量化选股模型训练方案(Master Plan)

## 一、项目目标

**核心目标**: 训练高性能A股选股模型,实现:
- **高夏普比率** (Sharpe Ratio > 2.0)
- **低回撤** (Max Drawdown < 15%)
- **高收益率** (年化收益 > 30%)
- **稳定性** (月度胜率 > 60%)

## 二、技术架构设计

### 2.1 混合学习框架

采用**多层次混合学习架构**,结合三大技术优势:

```
┌─────────────────────────────────────────────────┐
│          Ensemble Meta-Learner (RL)            │
│     (强化学习优化组合权重与仓位管理)              │
└──────────────┬──────────────────────────────────┘
               │
       ┌───────┴────────┬────────────┐
       │                │            │
   ┌───▼────┐      ┌────▼───┐   ┌───▼────┐
   │ Deep   │      │ ML     │   │ RL     │
   │ Ranker │      │ Scorer │   │ Agent  │
   │(Transf)│      │(LightGBM)  │(PPO)   │
   └────────┘      └────────┘   └────────┘
       │                │            │
       └────────┬───────┴────────────┘
                │
         ┌──────▼──────┐
         │ Feature     │
         │ Engineering │
         └─────────────┘
```

### 2.2 三层模型体系

#### **Layer 1: 特征工程层**
- **基础特征** (200+维):
  - 技术指标: MACD, RSI, KDJ, 布林带, 成交量指标
  - 基本面: PE, PB, ROE, 营收增长率, 利润增长率
  - 市场结构: 板块强度, 市场情绪, 资金流向
  - 量价关系: 量价背离, 筹码分布, 主力行为
  
- **高阶特征** (100+维):
  - 时序特征: 5/10/20/60日动量、波动率、趋势强度
  - 相对强度: 相对大盘/板块的超额收益
  - 交叉特征: 特征组合与非线性变换
  - 因子暴露: Fama-French五因子、动量因子

#### **Layer 2: 基础预测模型**

**模型A: Transformer排序模型** (Deep Learning)
```python
架构设计:
- Input: [batch, seq_len=20, features=300]
- Temporal Encoding: 学习时序模式
- Multi-Head Attention: 捕捉特征交互
- Ranking Head: ListNet/ListMLE损失
- Output: 股票排序分数 (0-1)

优势: 捕捉复杂非线性关系,时序建模能力强
```

**模型B: LightGBM集成模型** (Machine Learning)
```python
架构设计:
- Boosting树深度: 6-8
- 叶子节点: 64
- Learning rate: 0.05
- 特征重要性正则化
- 目标: 预测未来N日收益率

优势: 训练快速,特征重要性可解释,鲁棒性强
```

**模型C: PPO强化学习Agent** (Reinforcement Learning)
```python
架构设计:
- State: 市场状态 + 持仓状态 + 模型预测
- Action: 选股权重分配 (连续动作空间)
- Reward: Sharpe + Return - Drawdown惩罚
- Policy Network: Actor-Critic架构

优势: 直接优化投资目标,学习动态调仓策略
```

#### **Layer 3: 元学习集成层**

使用**加权集成 + 强化学习优化**:
- 动态权重: 根据市场状态调整各模型权重
- 风险控制: 集成层内置止损、仓位管理
- 自适应: 根据历史表现自动调优

## 三、训练策略设计

### 3.1 数据准备

**数据范围**:
- 时间跨度: 2015-2026 (11年完整牛熊周期)
- 股票池: A股全市场 (剔除ST、退市、停牌)
- 采样频率: 日频数据
- 标注策略: 未来N日收益率 (N=5/10/20可调)

**数据分割**:
```
训练集: 2015-2023  (70%)  → 学习历史规律
验证集: 2024-2025  (15%)  → 超参数调优
测试集: 2026       (15%)  → 最终评估
```

**数据增强**:
- 时序扰动: 轻微噪声注入
- 市场状态采样: 平衡牛市/熊市/震荡市样本
- 板块轮动模拟: 增强跨板块泛化能力

### 3.2 训练流程

#### **阶段1: 基础模型预训练** (2周)

**Step 1: Transformer排序模型**
```yaml
目标: 学习股票相对排序
损失函数: ListNet Loss + Ranking Correlation
训练epochs: 50
学习率: 1e-4 (余弦退火)
批次大小: 256
优化器: AdamW (weight_decay=0.01)
Early Stopping: 验证集Spearman相关性不提升10轮停止
```

**Step 2: LightGBM集成模型**
```yaml
目标: 预测绝对收益率
损失函数: MSE (回归)
迭代轮数: 1000
特征采样: 0.8
数据采样: 0.8
正则参数: lambda_l1=0.1, lambda_l2=0.5
评估指标: IC (信息系数), Rank IC
```

**Step 3: PPO强化学习**
```yaml
目标: 最大化Sharpe比率
状态空间: 市场特征(100维) + 持仓(50维) + 预测(10维)
动作空间: Top-N选股权重 (N=10-50)
奖励函数: 
  R = α·Sharpe + β·Return - γ·Drawdown - δ·Turnover
  α=0.5, β=0.3, γ=0.15, δ=0.05
训练步数: 1M steps
PPO超参: clip_ratio=0.2, value_coef=0.5, entropy_coef=0.01
```

#### **阶段2: 集成优化** (1周)

**Ensemble策略**:
```python
最终预测 = w1·Transformer + w2·LightGBM + w3·PPO
权重学习:
- 方法1: 验证集网格搜索最优权重
- 方法2: 元学习器(小型神经网络)动态预测权重
- 方法3: 强化学习优化组合策略
```

**风险控制模块**:
- 仓位管理: Kelly准则动态调整
- 止损机制: 单股-7%, 组合-10%触发
- 换手率控制: 日换手率<20%
- 行业分散: 单行业权重<30%

#### **阶段3: 回测验证** (3天)

**评估指标体系**:
```yaml
收益指标:
  - 年化收益率 (目标>30%)
  - 累计收益率
  - 超额收益 (vs 沪深300)

风险指标:
  - 夏普比率 (目标>2.0)
  - 最大回撤 (目标<15%)
  - Calmar比率
  - Sortino比率

稳定性指标:
  - 月度胜率 (目标>60%)
  - 信息比率 IR
  - 胜率/盈亏比
  - 换手率

排序能力:
  - Spearman相关系数 (目标>0.15)
  - IC均值 (目标>0.05)
  - Top-10 Capture Rate (目标>12%)
```

### 3.3 Loss函数设计

#### **Transformer模型: 混合Ranking Loss**
```python
def ranking_loss(pred_scores, true_returns):
    # ListNet: 排列概率分布损失
    listnet_loss = -sum(p_true * log(p_pred))
    
    # Spearman相关性损失
    spearman_loss = 1 - spearman_corr(pred_scores, true_returns)
    
    # Top-K精度损失(重点优化头部)
    topk_loss = focal_loss(pred_scores[:k], true_returns[:k])
    
    return 0.4*listnet_loss + 0.3*spearman_loss + 0.3*topk_loss
```

#### **LightGBM: 自定义评估指标**
```python
def ic_metric(y_pred, y_true):
    """信息系数IC作为优化目标"""
    return 'IC', pearson_corr(y_pred, y_true), True
```

#### **PPO: 复合奖励函数**
```python
def reward_function(portfolio_return, drawdown, turnover, sharpe):
    # 收益奖励
    return_reward = portfolio_return * 10
    
    # 回撤惩罚(非线性)
    drawdown_penalty = -100 * (drawdown ** 2) if drawdown > 0.1 else -10 * drawdown
    
    # 换手率惩罚
    turnover_penalty = -5 * max(0, turnover - 0.2)
    
    # 夏普奖励(稀疏奖励)
    sharpe_bonus = 50 if sharpe > 2.0 else 0
    
    return return_reward + drawdown_penalty + turnover_penalty + sharpe_bonus
```

## 四、实施计划

### 4.1 开发路线图

**Week 1-2: 基础设施搭建**
- [x] 数据pipeline构建
- [ ] 特征工程库开发
- [ ] 训练框架搭建(PyTorch + LightGBM)
- [ ] 评估与回测系统

**Week 3-4: Transformer模型**
- [ ] 模型架构实现
- [ ] 训练循环与日志
- [ ] 超参数调优
- [ ] 首次性能评估

**Week 5-6: LightGBM模型**
- [ ] 特征工程优化
- [ ] 模型训练与调参
- [ ] 特征重要性分析
- [ ] 模型融合测试

**Week 7-8: PPO强化学习**
- [ ] 环境定义(Gym接口)
- [ ] PPO智能体实现
- [ ] 大规模训练
- [ ] 策略回测

**Week 9: 集成与优化**
- [ ] 三模型集成
- [ ] 元学习器训练
- [ ] 端到端调优
- [ ] 风险控制集成

**Week 10: 测试与部署**
- [ ] 完整回测(2015-2026)
- [ ] 压力测试
- [ ] 生产环境部署
- [ ] 监控系统上线

### 4.2 技术栈

**深度学习**:
- PyTorch 2.0+ (GPU训练)
- transformers库
- PyTorch Lightning (训练框架)

**机器学习**:
- LightGBM
- scikit-learn
- optuna (超参数优化)

**强化学习**:
- Stable-Baselines3 (PPO实现)
- Gymnasium (环境)

**数据处理**:
- pandas, numpy
- polars (高性能)
- pyarrow

**回测框架**:
- backtrader / zipline
- 自研回测引擎

**部署**:
- FastAPI (推理服务)
- Docker
- Redis (缓存)

### 4.3 资源需求

**硬件**:
- GPU: NVIDIA RTX 3090/4090 (24GB显存)
- CPU: 16核+
- 内存: 64GB+
- 存储: 2TB SSD

**数据**:
- 行情数据: Tushare / AKShare
- 财务数据: 同花顺 / Wind
- 另类数据: 新闻情感、资金流向

## 五、风险控制

### 5.1 过拟合防范

- Dropout (0.3) + L2正则化
- Early Stopping (耐心值=10)
- 数据增强
- K-Fold交叉验证
- 时序验证(禁止未来数据泄露)

### 5.2 市场适应性

- 滚动训练: 每月用最新数据微调
- 市场状态识别: 牛市/熊市/震荡市自适应
- 动态特征选择: 剔除失效因子

### 5.3 实盘风险控制

- 最大单日亏损: 3%
- 最大回撤: 15%
- 分批建仓: 避免冲击成本
- 流动性过滤: 剔除成交量不足标的

## 六、预期成果

### 6.1 性能目标

| 指标 | 目标值 | 对比基准(沪深300) |
|-----|--------|------------------|
| 年化收益率 | 35%+ | 10% |
| 夏普比率 | 2.2+ | 0.6 |
| 最大回撤 | <12% | 25% |
| 月度胜率 | 65%+ | 50% |
| 信息比率 | 1.5+ | - |
| Calmar比率 | 3.0+ | 0.4 |

### 6.2 可交付成果

1. **训练好的模型**
   - Transformer排序模型 (checkpoint)
   - LightGBM模型 (pickle)
   - PPO策略网络 (checkpoint)
   - 集成模型 (完整pipeline)

2. **推理服务**
   - FastAPI接口
   - 每日选股结果
   - 实时监控面板

3. **文档**
   - 模型架构说明
   - 训练手册
   - API文档
   - 回测报告

4. **代码库**
   - 清晰的项目结构
   - 单元测试 (覆盖率>80%)
   - CI/CD pipeline

## 七、后续迭代方向

### 7.1 短期优化 (1-3个月)

- 引入分钟级高频数据
- 增加舆情/新闻NLP特征
- 优化交易执行算法(降低滑点)
- A/B测试不同集成策略

### 7.2 中期扩展 (3-6个月)

- 多周期模型(日内、周度、月度)
- 跨市场套利(A股+港股+美股)
- 期权对冲策略
- 量化择时模块

### 7.3 长期愿景 (6-12个月)

- 端到端强化学习(从原始数据到交易决策)
- 多智能体博弈建模
- 因果推断增强预测
- 自动化策略挖掘

---

## 附录: 关键技术细节

### A1. Transformer架构详细设计

```python
class StockRankingTransformer(nn.Module):
    def __init__(self, d_model=256, nhead=8, num_layers=6):
        super().__init__()
        # 特征嵌入
        self.feature_embedding = nn.Linear(300, d_model)
        
        # 位置编码(时序)
        self.positional_encoding = SinusoidalPositionalEncoding(d_model)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead,
            dim_feedforward=1024,
            dropout=0.3,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # 排序头
        self.ranking_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)  # 输出排序分数
        )
    
    def forward(self, x):
        # x: [batch, seq_len, features]
        x = self.feature_embedding(x)
        x = self.positional_encoding(x)
        x = self.transformer(x)
        scores = self.ranking_head(x[:, -1, :])  # 使用最后时刻
        return scores.squeeze(-1)
```

### A2. PPO环境定义

```python
class StockSelectionEnv(gym.Env):
    """A股选股环境"""
    def __init__(self, data, initial_cash=1000000):
        self.data = data
        self.initial_cash = initial_cash
        
        # 状态空间: 市场特征 + 持仓 + 模型预测
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(160,)
        )
        
        # 动作空间: Top-50股票权重分配
        self.action_space = gym.spaces.Box(
            low=0, high=1, shape=(50,)
        )
    
    def step(self, action):
        # 执行交易
        weights = action / action.sum()  # 归一化
        returns = self.data.get_next_returns()
        portfolio_return = (weights * returns).sum()
        
        # 计算奖励
        reward = self._compute_reward(portfolio_return)
        
        # 更新状态
        self.state = self._get_next_state()
        done = self._is_episode_done()
        
        return self.state, reward, done, {}
    
    def _compute_reward(self, portfolio_return):
        """复合奖励函数"""
        # 见前文reward_function定义
        ...
```

### A3. 特征重要性分析

训练完成后,分析LightGBM特征重要性:

```python
import shap

# SHAP值分析
explainer = shap.TreeExplainer(lgb_model)
shap_values = explainer.shap_values(X_test)

# 可视化Top-20特征
shap.summary_plot(shap_values, X_test, max_display=20)

# 特征筛选: 保留累计重要性>95%的特征
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': lgb_model.feature_importances_
}).sort_values('importance', ascending=False)

cumsum = importance_df['importance'].cumsum() / importance_df['importance'].sum()
selected_features = importance_df[cumsum <= 0.95]['feature'].tolist()
```

---

**方案版本**: v1.0  
**创建日期**: 2026-10-04  
**负责人**: 52Pig  
**状态**: 待执行

