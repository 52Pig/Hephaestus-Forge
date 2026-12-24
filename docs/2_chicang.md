这些都是基于A股市场场景
线上实时交易项目地址：D:\tool\pycharm_workspace\Hermes
离线回测项目地址：D:\software\atropos

模型离线训练和推理项目根目录：D:\tool\pycharm_workspace\Hephaestus-Forge
阅读这个项目里的所有源码（我理解重点应该是看数据读取，数据格式）。

结合电脑硬件配置CPU，内存，GPU，实现任何需求都不能让电脑崩溃，死机，烧掉等。
不要修改项目里面的任何已有代码，做任何需求都要新建代码，不能修改已有的代码。
在D:\tool\pycharm_workspace\Hephaestus-Forge\1_xuangu.md中的选股模型做好之后，我们接着开发动态持仓量模型
这是一个深度强化学习模型，假设持仓股票N只，每只股票的仓位比例大小是0~1之间的数值，N只股票的总比例加起来和为1，总资金量CASH
这个模型的目的就是每半小时推理一次每只股票最合适的仓位大小，允许是0，允许是1；但总股票持仓比例总和是1

先帮我设计一套方案

---

# 动态持仓量模型（chicang_sizer）设计方案

> 本文档只做方案设计，不涉及代码实现。所有代码将来都会新建在 `Hephaestus-Forge` 下的独立目录，
> 不修改 `models/`、`training/`、`environment/`、`config.py` 等任何已有文件。

## 0. 调研结论摘要（决定本方案取舍的关键依据）

写方案前，先梳理了三个项目里跟"持仓权重"相关的现有代码，结论如下（细节见各章节引用）：

1. **`models/portfolio_optimizer.py` + `training/ppo_trainer.py`**（Hephaestus-Forge 现有 PPO 组合优化代码）是半成品：
   - 权重约束用的是 `sigmoid → clip → 归一化` 三步近似（`_constrain_action`），归一化在 clip 之后做，理论上不能严格保证 clip 边界；
   - `action_dim` 固定死在网络初始化时，不支持变长 N；
   - 训练循环是"单步 bandit"式（`done` 恒为 `False`），不是真正的多步序贯 MDP；
   - `environment/trading_env.py`、`environment/trading_env1.py`、`environment/reward_calculator1.py` 三个文件均**未被任何训练入口调用**，是孤立的实验代码。
   - **结论：这条链路只能作为"PPO 更新公式怎么写"的参考（GAE、clip loss、梯度裁剪），不能作为新模型的地基直接复用。**

2. **`D:\software\atropos\portfolio\`**（回测引擎的组合管理模块）工程成熟度最高：
   - `constraints.py` 的 `Constraint` 体系（`is_satisfied` / `project` 两个方法）里的 `FullInvestmentConstraint` 用"总和缩放"的方式把任意权重精确投影到和为 1 的可行集，比 sigmoid+clip+归一化严谨；
   - `state.py` 的 `Position.settled_quantity` 字段把"T+1 可卖数量"显式建模为一等字段；
   - `rebalance.py` 的 `RebalanceLogic.rebalance()` 完整实现了"目标权重 → 整手对齐 → T+1 截断 → 现金约束缩放 → 具体订单"的转换链路。
   - **结论：新模型的"目标权重 → 可执行订单"这一层，设计上直接照抄这套思路（不跨项目导入代码，Hephaestus-Forge 里新写一份同构实现）。**

3. **数据现状**：xtdata 底层接口支持 `period='30m'`，但训练特征构建脚本（`data_source/`）和选股模型 `recall/top10_exploration/` 目前**全部是日频**，没有任何半小时管道的先例代码。

4. **已与你确认的三个关键设计决策**（详见后续对应章节）：
   - 允许现金作为"隐藏的第 N+1 项"吸收剩余权重，即约束是 `sum(weights) ≤ 1`；
   - 候选股票池直接对接 `top10_ranker` 的 Top10（N 固定为 10，不做二次扩池筛选）；
   - 第一阶段先做**日频**版本跑通选股→持仓→执行→回测的完整闭环，验证 reward 设计和训练稳定性后，再升级到半小时频率。

---

## 1. 问题边界与模块定位

```
[top10_ranker]                [chicang_sizer]                    [执行层]
每日/未来每半小时  --Top10-->  动态持仓量RL模型  --目标权重-->   仓位->订单转换
选出最强N=10只候选股票          (本方案)                          (整手/T+1/现金约束)
                                                                        |
                                                                        v
                                                          Hermes(实盘) / atropos(回测) 下单执行
```

- `chicang_sizer` **不做选股**，只对 `top10_ranker` 已经给出的 N=10 只候选股票，决定"每只买多少比例、要不要空仓、要不要留现金"。
- `chicang_sizer` **不直接下单**，只输出目标权重字典 `{code: weight}`（`sum(weight) ≤ 1`）。目标权重转具体订单是独立的执行层（第 7 章），推理侧和回测侧共用同一套转换逻辑，保证"模型看到的约束"和"真实能执行的约束"一致。
- 第一阶段（MVP）范围：**日频**，收盘后用当天 `top10_ranker` 的 Top10 结果 + 历史特征，输出次日的目标持仓权重；用离线历史数据训练、用类似 atropos 的方式做序贯回测评估。半小时频率是二期（见第 11 章），本方案先把地基打对。

---

## 2. 强化学习问题形式化（MDP）

### 2.1 决策频率与 Episode

- 一个 Episode = 一段连续交易日区间（如 60 个交易日），每个交易日收盘后做一次决策（次日执行）。
- 每个 timestep 对应一个交易日；这是与现有 `ppo_trainer.py`"单步 bandit"最大的区别——这里的 `done` 只在 episode 末尾为 `True`，中间步骤的仓位状态会真实地滚动到下一步，reward 依赖上一步的动作。

### 2.2 状态 State（在 t 日收盘后观测）

由两部分拼接：

**(a) 候选股票特征**（复用 `top10_ranker` 已算好的右塔特征，避免重复造轮子）：
- 对 Top10 中每只股票：`top10_ranker` 右塔的股价/成交量多周期斜率序列、股票 embedding、板块/题材 embedding、以及**该股票当天的排序打分/强度分**（即 `top10_ranker` 模型的输出 logit 或 rank score，作为"这只股票有多强"的直接信号喂给持仓量模型，不用重新计算）。
- 额外新增（`top10_ranker` 没有但持仓量决策必须要的）：**当前持仓状态**——
  - 该股票当前持仓比例（若不在当前持仓中则为 0）
  - 该股票的浮动盈亏比例
  - 该股票的已结算（T+1 可卖）持仓比例
  - 是否停牌/一字涨跌停（不可交易标记，供动作 mask 使用）

**(b) 组合与市场层特征**：
- 当前现金比例
- 当前组合总市值相对初始资金的净值曲线近期统计（近 5/10/20 日收益、波动率、回撤）
- `top10_ranker` 左塔的全市场强度特征（大盘热度、市场是否普涨/普跌），复用其"左塔"输出，不重新计算

State 的设计原则：**能复用 `top10_ranker` 已算好的特征就复用，新模型只新增"持仓状态"和"组合状态"这两类它独有的信息**——这也是当前 `models/portfolio_optimizer.py` 状态设计里缺失的部分（第 0 章指出它完全不含持仓/现金）。

### 2.3 动作 Action（核心设计点）

动作是一个 **11 维向量**：10 只候选股票的权重 + 1 维"现金"权重，经 **softmax** 输出，天然满足：
- 每一维 ∈ (0, 1)
- 11 维之和恒为 1（其中第 11 维就是现金比例，前 10 维之和 = 1 − 现金比例 ≤ 1）

这直接替代现有代码里"sigmoid → clip → 归一化"的近似做法，用 softmax 从数学上精确满足"权重和为 1"，不需要再额外做投影（比 atropos 的 `FullInvestmentConstraint.project()` 更进一步：softmax 让约束在网络输出层就精确满足，projection 留给"最大单票仓位上限"这类额外约束去做，见 2.5 节）。

对于停牌/涨跌停无法交易的候选股票，在 softmax 之前对其 logit 加 `-inf` mask，保证其权重严格为 0（而不是训练后再强制置零导致其他权重不满足和为 1）。

### 2.4 为什么用 softmax 而不是现有代码的高斯分布

`ppo_trainer.py` 现在用的是"每维独立高斯采样再约束"，这在数学上不是 simplex 分布，采样效率低、且需要事后修正。业界做资产配置 RL 更常见的两种做法：
- **Dirichlet 分布**：天然定义在 simplex 上，适合需要采样探索（训练期）且要严格满足和为 1 的场景；
- **Softmax + 温度**：确定性映射，配合 PPO 的"logits 加噪声再 softmax"或"Gumbel-softmax"做探索。

本方案选择 **softmax 确定性输出 + 训练期在 logit 层加高斯噪声做探索**（等价于对 softmax 前的分数做扰动），原因：
- 比 Dirichlet 参数化更简单，reparameterization 和熟悉的 PPO log-prob 计算兼容性更好；
- 后续如果要精确控制探索强度，可以再切换成 Dirichlet，不影响网络结构（只影响输出层怎么转成分布）。

方案文档先明确写这个选择，具体在实现阶段如训练效果不理想，可以在这一层切换为 Dirichlet，不影响整体架构。

### 2.5 动作后处理：约束投影（训练环境内部用，推理执行层再做一次，见第 7 章）

softmax 已经保证"非负 + 和为 1"，但还有两类约束 softmax 管不到，训练环境里在动作生效前做投影（参照 atropos `Constraint.project` 的思路新写，不导入 atropos 代码）：
- **单票上限**（如单只不超过 40%，避免过度集中）：超限部分裁剪，多出的权重按比例回补给现金；
- **换手率上限**（可选，二期再加）：本次目标权重相对上一次权重的变化幅度过大时按比例向当前权重收缩。

### 2.6 奖励 Reward

沿用现有 `PPOConfig.reward_weights` 的"多目标加权"思路，但重新设计成**真正依赖多步滚动**的版本（现有实现因为是单步 bandit，很多项如"回撤""换手率"其实无法正确定义）：

| 分项 | 定义 | 目的 |
|---|---|---|
| 组合当日收益 | `log(总资产_t / 总资产_{t-1})` | 主奖励 |
| 相对基准超额收益 | 组合收益 − 等权买入 Top10 的收益 | 检验 RL 是否比"傻瓜式等权"更好 |
| 波动/回撤惩罚 | 近窗口滚动最大回撤的负值 | 抑制过度冒险 |
| 换手成本惩罚 | 按 `RebalanceLogic` 算出的实际交易成本（佣金+印花税+滑点） | 让模型感知真实交易摩擦，不是简化的 0.001 系数 |
| 空仓/现金惩罚（可调符号） | 现金比例过高时的小额惩罚或奖励，取决于市场强度特征 | 引导模型在强市场满仓、弱市场加现金 |

**关键差异点**：换手成本这一项直接用第 7 章"执行层"算出的真实费用（复用 atropos `execution/cost.py` 的费率结构重新实现，含佣金/印花税/过户费/滑点），而不是像现有代码一样用一个粗糙的 `transaction_cost=0.001` 系数——这样训练出的模型才会正确权衡"调仓收益"和"调仓成本"。

### 2.7 T+1 与涨跌停在环境里如何模拟

这是 A 股特有、且第 0 章调研发现"四处代码都没做全"的地方，训练环境（第 6 章新建的模拟器）里必须包含：
- 每只持仓维护 `settled_quantity`（结构参照 atropos `Position`，新写不导入）；当日买入的份额不计入次日之前的可卖数量；
- 动作要求"减仓"某只股票时，实际可执行的卖出量被 `min(请求卖出量, settled_quantity)` 截断；若模型输出的目标权重要求卖出超过可卖数量，环境按能卖多少卖多少，剩余持仓被动保留，reward 里对这种"越权指令"给予小额惩罚，让模型学会规避；
- 涨跌停：若某股票当日一字涨停/跌停（无法成交),对应动作强制不生效（该股票权重维持前一日实际权重，不是模型想要的目标权重），同样计入"指令未被满足"的惩罚信号。

---

## 3. 网络结构设计

### 3.1 结构选型：Set-Encoder + Self-Attention（而不是简单拼接 MLP）

现有 `models/portfolio_optimizer.py` 的 Actor 是"把 10 只股票特征拼成一个长向量喂 MLP"。这种结构有个隐患：MLP 会把"第 3 个位置"这个顺序信息也学进去，如果哪天 `top10_ranker` 输出的 10 只股票顺序发生变化（比如按分数降序 vs 按代码排序），同样的股票组合会被网络当成不同的输入。

本方案采用结构：

```
每只候选股票特征(2.2节a部分)
        │
        ▼
   共享的 StockEncoder (MLP, 权重共享，10只股票用同一份)
        │
        ▼
  10个股票向量 + 1个"现金"占位向量(可学习参数，代表现金这个选项)
        │
        ▼
   Self-Attention 层（1~2层，做"候选股票之间互相比较强弱"）
        │
        ▼
   每个位置接一个 Linear 输出 1 个 logit（11个位置 → 11个logit）
        │
        ▼
   停牌/涨跌停 mask（对应logit设为-inf）
        │
        ▼
       softmax → 目标权重（11维，含现金）
```

- `StockEncoder` 权重共享 + Self-Attention，使网络对"候选股票的顺序"天然不敏感（排列不变），且为二期"候选池从固定 10 只扩展到可变 N 只"预留了结构上的扩展空间（Self-Attention 本身支持变长序列，届时只需要把 padding/mask 逻辑打开，不需要重新设计网络）。
- 复杂度：候选数固定为 10（+1 现金），Self-Attention 的计算量远小于 `top10_ranker` 主模型（那个是全市场候选序列），对 GPU 几乎没有压力（第 9 章硬件评估）。
- Critic 网络结构镶同样的 Encoder（可与 Actor 共享底层 StockEncoder 参数，做值函数 head 时对 attention 输出做均值池化后接 MLP 输出标量 value）。

### 3.2 与 `top10_ranker` 的特征复用接口

`top10_ranker` 右塔在给出排序分之前，已经算好了每只股票的 embedding 和多周期斜率序列（`recall/top10_exploration/config.py::FeatureConfig`）。`chicang_sizer` 的 `StockEncoder` 输入直接对接这部分中间特征（约定一个"特征导出"接口，由 `top10_ranker` 推理时顺手把每只候选股票的右塔中间向量存下来，`chicang_sizer` 读取即可），避免重复计算 embedding。这个接口的具体字段格式，等 `top10_ranker` 推理落地（`1_xuangu.md` 第 4 步的 Triton 服务）时再确定，本方案先占位。

---

## 4. 训练算法：PPO（沿用思路，环境与更新细节重做）

- **可复用**：`training/ppo_trainer.py` 里 GAE 计算、PPO-clip loss、自适应 clip range、梯度裁剪的写法思路，可以作为新代码的参考模板（不导入、不修改原文件，在新目录里参照着重写一份，适配新的 state/action 定义）。
- **必须重做**：
  - 真正的多步 rollout：一个 episode 内按交易日顺序滚动，`state_{t+1}` 依赖 `state_t` 执行动作后的持仓结果，而不是每步独立采样；
  - Buffer 按 episode 组织（GAE 在 episode 内部计算，不跨 episode 泄漏）；
  - 动作分布从"高斯+近似约束"换成"softmax+logit扰动"（2.4节），对应的 log-prob 计算方式要重写。
- 超参初始值参考现有 `PPOConfig`（`gamma=0.99, gae_lambda=0.95, clip_epsilon=0.2, entropy_coef` 等），但训练过程中需要重新调优，不能假设现有数值直接适用于新的 state/action 定义。

---

## 5. 训练数据来源

- 底层价格/成交量数据：复用项目现有的日线数据管道（`data_source/`、`utils.py` 里已验证过的 `period='1d'` 调用），不新建数据源。
- 每日候选 Top10：训练阶段需要"历史上每一天 `top10_ranker` 会选出哪 10 只股票"——如果 `top10_ranker` 训练/回测阶段已经产出了历史每日 Top10 记录，直接复用；如果没有，需要先跑一遍 `top10_ranker` 的历史推理，把每天的 Top10 及其右塔中间特征存下来，作为 `chicang_sizer` 训练集的输入。这一步依赖 `top10_ranker` 先落地，是明确的前置依赖。
- 训练/验证/测试按时间切分（不能随机打乱，avoid 未来数据泄漏），与现有 `DataConfig.train_ratio/val_ratio/test_ratio` 的时间序列切分习惯一致。

---

## 6. 训练环境（新建轻量模拟器，不依赖 atropos 代码）

新建一个独立的、专为本模型训练用的轻量回测模拟器（放在 `chicang_sizer/env/` 下），设计上**参照** atropos `portfolio/state.py`（`Position.settled_quantity` 字段）和 `portfolio/rebalance.py`（整手/T+1/现金约束的转换逻辑），但是**独立实现，不 import atropos 的任何模块**——原因：
1. 两个项目物理上不在同一个 git 仓库/环境里，跨项目 import 会引入不必要的路径耦合；
2. 训练环境需要对接口做适配（比如要暴露"当前 state 向量"给 RL agent，atropos 的 `PortfolioTracker` 没有这个职责，混在一起会让两个项目的边界变模糊）。

模拟器职责：
- 维护现金、持仓、`settled_quantity`（T+1）；
- 接收模型输出的目标权重 → 调用"仓位转订单"逻辑（第 7 章，与推理执行层共用同一份实现）→ 结算成交、更新持仓、计算真实交易成本；
- 处理涨跌停不可成交的情况；
- 每步产出下一个 state、reward、done。

---

## 7. 执行层：目标权重 → 具体订单（推理和训练回测共用）

新建 `chicang_sizer/execution/` 模块，参照 atropos `portfolio/rebalance.py::RebalanceLogic` 的设计（同样独立重写，不导入）：

- **整手对齐**：买入按 100 股整数倍向下取整；卖出允许把零股尾数一次性清空（对齐 Hermes `dragon_v6.py` 里已验证过的实盘规则）。
- **T+1 截断**：卖出量不超过 `settled_quantity`。
- **现金约束**：所有买单总额超过可用现金（含预留缓冲）时按比例缩放。
- **最小成交额过滤**：过小的调仓指令（如变动市值 < 5000 元）直接忽略，避免高频小额调仓推高成本却收益甚微。
- **涨跌停过滤**：无法成交的股票从本轮订单中剔除。

这一层是**推理时接入 Hermes 下单前的最后一道转换**，也是**训练时环境模拟成交的核心逻辑**——两处共用同一份代码，保证"训练时模型学到的约束"和"实盘执行时真正生效的约束"完全一致，这是当前 `models/portfolio_optimizer.py` 那条链路完全没有考虑的一层（它训练完直接输出权重，没有"权重怎么变成实盘订单"这一步的设计）。

---

## 8. 目录规划（全部新建，不改动任何已有文件）

```
Hephaestus-Forge/
└── chicang_sizer/                      # 新建根目录，与 recall/top10_exploration/ 平级
    ├── __init__.py
    ├── config.py                       # ChicangConfig，独立命名空间，风格参照 recall/top10_exploration/config.py
    ├── data/
    │   ├── __init__.py
    │   └── build_training_episodes.py  # 拼接 top10_ranker历史Top10 + 日线数据 → episode样本
    ├── env/
    │   ├── __init__.py
    │   ├── portfolio_state.py          # Position/PortfolioState等数据结构（参照atropos思路独立实现）
    │   └── trading_simulator.py        # 训练用轻量序贯环境（第6章）
    ├── execution/
    │   ├── __init__.py
    │   └── rebalance_logic.py          # 目标权重→订单（第7章，训练/推理共用）
    ├── models/
    │   ├── __init__.py
    │   ├── stock_encoder.py            # 共享StockEncoder
    │   └── attention_policy.py         # Actor(softmax输出) + Critic
    ├── training/
    │   ├── __init__.py
    │   └── ppo_trainer.py              # 新的PPO更新循环（参照现有ppo_trainer.py思路重写）
    ├── inference/
    │   ├── __init__.py
    │   └── infer_daily_weights.py      # 收盘后跑一次推理，输出次日目标权重
    └── checkpoints/                    # 训练产物，独立于原有checkpoints/目录
```

命名和分层风格与已有的 `recall/top10_exploration/` 保持一致（独立 config、独立 checkpoints、不共享任何现有模块的全局状态）。

---

## 9. 硬件安全评估

结合已确认的硬件配置（24 逻辑核 CPU、RTX 5090 Laptop 24GB 显存、约 64GB 内存）：

- 本模型的问题规模远小于 `top10_ranker`（选股模型要处理全市场候选序列），这里候选集固定为 10+1，Self-Attention 序列长度是 11，网络参数量级预计在百万参数以内，训练时显存占用可以控制在 1~2GB 量级，**没有 OOM 风险**。
- 仍然沿用 `recall/top10_exploration/config.py::HardwareConfig` 的同款设计模式（新建同构的 `HardwareConfig`，不是复用同一个实例）：显存/内存监控阈值、OOM 自动 batch_size 折半重试、watchdog 轮询。虽然本模型风险很低，但保留这层防护是"零成本的保险"，不增加实质复杂度。
- 训练数据量（每日一条 episode 样本，历史几年数据）规模很小，不涉及大规模数据并行加载，`num_workers` 可以设置得更保守（如 2），没必要占用选股模型训练时的 CPU 资源。

---

## 10. 评估与验收指标

训练完成后，在时间序列切分的测试集上跑序贯回测，对比以下几组基准（对齐 atropos `portfolio/optimizer.py` 里已有的几个非 RL baseline 的思路，作为新模型的对照）：

1. **等权基准**：Top10 等权买入（1/10 each），不动态调仓；
2. **按强度比例分配基准**：权重与 `top10_ranker` 打分成正比（归一化）；
3. **RL 模型**（本方案）。

核心指标：年化收益、夏普比率、最大回撤、换手率、真实交易成本占比、"指令越权被截断"的频次（衡量模型有没有学会尊重 T+1/涨跌停约束）。RL 模型必须显著优于前两个基准，否则说明训练本身有问题，需要回头检查 reward 设计或环境模拟的正确性，而不是急着调超参。

---

## 11. 二期路线：升级到半小时频率

第一阶段验证通过后，升级到半小时频率需要做的独立工作（不在本阶段范围内，先列出以便规划）：

1. **数据管道半小时化**：`data_source/` 需要新增按 `period='30m'` 拉取行情、构建特征的脚本（xtdata 接口层已支持，但需要新写完整链路，工作量与日频链路相当）。
2. **`top10_ranker` 半小时化**：选股模型本身目前是纯日频设计（`build_daily_universe.py` 的 CLI 是 `<YYYYMMDD>`），要先有半小时级的候选股票输出，`chicang_sizer` 才有输入可用——这是并行工程，不是"顺便"的小改动。
3. **状态特征补充盘中信息**：分钟级涨跌停判断、盘中量价特征、Tick级流动性估计。
4. **调度对齐**：调仓触发要对齐 9:30/10:00/10:30…这类整点+半点边界，避免用简单的 `sleep(1800)` 导致时间漂移（参照 Hermes 现有的 60 秒级异步轮询框架改造，但目前没有半小时调仓的先例代码，需要新写）。
5. **交易成本重新评估**：半小时频率下换手会显著增加，第 2 章 reward 里的换手成本惩罚权重需要重新调优，避免模型学成"高频瞎调仓"。

---

## 12. 开放风险与后续需要确认的点

- `top10_ranker` 右塔中间特征的导出格式（第 3.2 节提到的接口）目前还不存在，需要等 `top10_ranker` 推理链路（Triton 服务）落地后才能定稿字段格式，本方案先留了占位。
- 训练用的"历史每日 Top10"数据目前也不存在，需要先跑通 `top10_ranker` 的历史回放推理来生成，这是 `chicang_sizer` 开工前的硬性前置依赖。
- Reward 里"现金惩罚/奖励"的符号和权重目前只有方向性设计（强市场鼓励满仓，弱市场鼓励持币），具体数值需要训练过程中用小规模实验调出来，不是能一次性定死的超参。
