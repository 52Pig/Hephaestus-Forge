# Hephaestus-Forge

The repository layout is intentionally compact. Public model components live in api/, business-side training code lives in src/, configuration lives in config/, operational entry points live in scripts/, tests live in tests/, and shared helpers live in utils/. See docs/ARCHITECTURE.md.

## Current project boundary

Hephaestus-Forge loads accepted datasets produced by `quant_etl`, trains and evaluates models, and exports ONNX and TensorRT Engine artifacts for `Atropos`. Raw-data ETL, minute-level aggregation, sector membership processing, corpus generation, and backtest report generation belong to the other projects. See [docs/REPOSITORY_MAP.md](docs/REPOSITORY_MAP.md) and [docs/PROJECT_BOUNDARIES.md](docs/PROJECT_BOUNDARIES.md).

> 当前项目只维护可复用的模型训练底座。历史 Top10 探索未形成有效策略，相关代码、专属产物和活动训练入口已删除；不要依赖旧的 Top10 路径。

## 当前目录约定

项目采用“源码、配置、实验、产物”四类边界：

```text
Hephaestus-Forge/
|- data/ (含 sources/) models/ training/       # 公共训练基础能力
|- recall/                                      # 召回模型方向
|- rank/                                     # 排序模型方向（Top10 属于此处）
|- position_manage/                         # 持仓量管理模型方向
|- evaluation/ inference/                       # 公共评估与推理边界
|- configs/ experiments/ docs/ tests/          # 配置、实验入口、文档、测试
|- output/                                    # 按训练生命周期管理的运行产物
|- archive/                                    # 已冻结历史实现
```

运行产生的文件统一写入 `output/<业务域>/<运行阶段>/<产物类型>/<模型族>/<模型版本>/<run_id>/`。业务域只有 `recall/`、`rank/`、`position_manage/`；运行阶段为 `training/`、`inference/`、`evaluation/`，分别保存权重、推理结果和评估报告，并在阶段内按 `logs/`、`cache/` 分类。`model_family` 表示模型族，`model_version` 表示可复现实验版本，`run_id` 表示同一版本的一次运行。版本通过配置和注册表表达，不复制 `model_v1.py`、`model_v2.py`；公共组件放在 `api/models/`，训练目标放在 `api/losses/`。无法归属业务域的数据审计和框架运行信息放在 `output/framework/`。

项目只保留三个业务研究方向：

1. `recall/`：从全市场或候选池生成可排序候选集。
2. `rank/`：对候选集建模、训练排序目标并输出排序结果。
3. `position_manage/`：根据预测信号、持仓状态和约束输出目标持仓或仓位调整。

`data/`、`models/`、`training/`、`evaluation/`、`inference/` 是三个研究方向共享的基础层，不新增第四套业务目录。

Hephaestus-Forge 是一个综合性量化交易框架，其设计灵感来源于希腊神话中的火神、锻造之神赫菲斯托斯及其精湛工艺。本项目提供完整的工具集，通过系统化的数据处理、特征工程和模型开发，锻造稳健的交易模型。

赫菲斯托斯是火与锻造之神，为众神打造精良的武器和工具。

---

## 目录结构

```
Hephaestus-Forge/
├── recall/                             # 召回模型和候选集探索
│   ├── data/              # 数据处理层
│   │   ├── local_sector_loader.py       # 本地板块数据加载器（新）
│   │   ├── feature_builder_v2.py        # 特征构建器 v2（新）
│   │   ├── preprocess_to_binary_topk_v2.py  # 预处理脚本 v2（新）
│   │   ├── feature_builder.py           # 特征构建器（旧版，参考）
│   │   ├── market_data_utils.py         # 行情数据工具
│   │   ├── stock_id_encoder.py          # 股票代码编码器
│   │   └── text_embedding_cache.py      # 文本 embedding 缓存
│   ├── models/            # 模型层
│   │   ├── dual_tower_v6.py            # 双塔模型 v6（同模态 attention + hit-bias）
│   │   ├── dual_tower_v5.py            # 双塔模型 v5（参考）
│   │   └── text_adapter.py             # 文本特征适配器
│   ├── training/          # 训练模块
│   │   ├── train_dual_tower_v6.py      # v6 训练脚本
│   │   ├── diagnose_sector_strength_cache.py  # 数据诊断脚本
│   │   └── INVESTIGATION_SUMMARY_theme_identical.md  # 问题调查报告
│   └── config.py          # 配置管理
├── data/                  # 通用数据处理层
│   ├── data_loader.py
│   ├── data_preprocessor.py
│   └── market_feature_generator.py
├── models/                # 通用模型层
│   ├── model_manager.py 
│   ├── multi_target_predictor.py
│   └── portfolio_optimizer.py
├── training/              # 通用训练模块
│   ├── joint_trainer.py 
│   ├── ppo_trainer.py
│   └── predictor_trainer.py
├── inference/             # 推理模块
│   ├── predictor_inference.py 
│   └── portfolio_inference.py
└── config/business/recall/config.yaml            # 模型训练配置文件
```

---

## Top-10 Ranker 双塔模型

历史 Top10 双塔探索已删除，未形成有效策略；相关 checkpoint 和运行产物也已清理。

该文档包含:
- 训练样本提取流程 (从原始数据到训练样本的完整过程)
- 完整特征列表 (左塔/右塔/日期上下文, 共 50+ 维特征)
- 特征提取方法 (板块强度/价量斜率/动量/技术指标/文本 embedding 等)
- 特征处理流程 (数据流图/缺失值处理/归一化策略)
- 详细网络架构 (双塔结构/attention 机制/GRU 编码/融合层, 含代码示例)
- 训练目标设计 (GRPO listwise loss/超参数/评估指标)
- 所有问题与解决方案 (industry_emb 全零/theme_emb 相同/数据源修复/v5 collapse 问题)

### 模型架构演进

#### v6 模型（最新版，2026-08）

**核心改进**：Same-modality attention + Hit-bias 机制

- **问题**：v5 模型的 overlap ratio 高达 18.3x（预测 top-10 与真实 top-10 的重叠股票数远超随机基准）
- **原因分析**：
  - Stock_id embedding：不同股票的 embedding 正交，query 只能匹配到完全相同的 key（过度依赖精确匹配）
  - Name/Theme embedding：BERT 文本向量在不同股票间高度相似，导致 attention 权重接近均匀分布（信号退化）
- **解决方案**：
  1. **Same-modality attention**：Query 和 Key 共享同一个 embedding 模块，精确匹配在结构上得到高 attention
  2. **Hit-bias**：手写多头 attention，在候选股票恰好是热门股票时给 softmax logits 加可学习偏置
  3. **分支独立**：Stock_id / Name / Theme 三个分支各自独立计算 attention，互不干扰

- **验证结果**（基于 v5 数据，industry_emb 全零）：
  - Stock_id 分支：hit/non-hit 权重比 50.4x（强烈偏好精确匹配）✓
  - Name 分支：相对方差从 v5 的 0.000124 提升到 0.349（信号显著增强）✓
  - Overlap ratio：从 v5 的 18.3x 降低到 13.9x（改进 24%）✓

**文件**：
- `recall/top10_exploration/models/dual_tower_v6.py`
- `recall/top10_exploration/training/train_dual_tower_v6.py`

#### v5 模型（参考）

**架构**：左塔（市场热度） + 右塔（候选股票），通过 attention 计算匹配分数

**问题**：
- Overlap ratio 高达 18.3x（预测过度集中在少数股票）
- Stock_id embedding 过度依赖精确匹配
- Name/Theme embedding 信号退化（attention 权重接近均匀）

**文件**：
- `recall/top10_exploration/models/dual_tower_v5.py`

---

### 数据加载修复（2026-08）

#### 问题背景

在 v6 模型验证时发现预处理数据存在问题：
1. **Industry embedding 全零**：所有 period 的 industry_emb 都是零向量
2. **Theme embedding 跨 period 完全相同**：所有 7 个 lookback period 的值完全一致

#### 根本原因

**Industry embedding 全零**：
- 旧版代码使用 `xtdata.get_sector_list()` 获取板块列表
- 配置文件中的行业前缀（"证监会行业"、"申证行业"）与实际前缀（"SW2"、"CSRC"）不匹配
- 筛选后得到空列表，top_industries() 返回 []，所有 slot 填充零向量

**Theme embedding 完全相同**：
- 代码逻辑正确（已通过模拟测试验证）
- 验证集前几天（2025年1月初）是新年第一周，市场行为特殊
- 不同回看窗口下的板块强度排序恰好完全相同（市场数据特性，非代码问题）

详见：`recall/top10_exploration/training/INVESTIGATION_SUMMARY_theme_identical.md`

#### 修复方案

**核心思路**：
- **板块成员列表**：从本地文件读取（不依赖 xtdata.get_sector_list()）
- **板块强度计算**：仍用 xtdata 获取行情数据（需要 QMT，但这是合理的）
- **右塔个股特征**：从本地文件读取行业/题材归属

**数据源变更**：

| 数据类型 | 旧版 | 新版 |
|---------|------|------|
| 行业板块成员 | xtdata.get_sector_list() | D:/tool/dataset/stock_pools.json (xt_bk 字段) |
| 题材板块成员 | xtdata.get_sector_list() | D:/tool/dataset/kpl_all_sector_stocks_details.csv |
| 右塔个股行业 | xtdata.get_sector_list() | 同行业板块数据源 |
| 右塔个股题材 | KplThemeLoader (本地CSV) | 同题材板块数据源 |
| 行情数据 | xtdata (QMT) | xtdata (QMT，未变更) |

**行业板块识别规则**：
- 从 stock_pools.json 的 `xt_bk` 字段筛选
- **SW2 开头**：申万二级行业（如 SW2综合、SW2综合金融）
- **CSRC 开头**：证监会行业分类（如 CSRC1金融保险和其他金融活动、CSRC2金融业）

**题材数据格式修复**：
- KPL CSV 中股票代码是浮点数（603986.0）
- 转换为 6 位字符串格式（603986）

#### 实现

**1. LocalSectorLoader**（`recall/top10_exploration/data/local_sector_loader.py`）

新增模块，负责从本地文件加载板块数据：

```python
class LocalSectorLoader:
    def __init__(self, 
                 stock_pools_json_path="D:/tool/dataset/stock_pools.json",
                 kpl_csv_path="D:/tool/dataset/kpl_all_sector_stocks_details.csv")
    
    # 右塔接口：获取个股的行业/题材列表（找不到返回 None）
    def get_stock_industries(self, stock_code: str) -> Optional[List[str]]
    def get_stock_themes(self, stock_code: str) -> Optional[List[str]]
    
    # 左塔接口：计算多周期板块强度
    def compute_multi_period_strength(
        self, trade_date: str, 
        lookback_days_list: List[int],
        sector_type: str = "industry"  # "industry" or "theme"
    ) -> Dict[int, DailySectorStrength]
```

**测试结果**：
- 成功加载 361 个行业板块（SW2: 262个，CSRC: 99个）
- 成功加载 238 个题材板块
- 覆盖 3,642 只股票（行业数据），4,158 只股票（题材数据）
- 平均每只股票 4 个行业，3.44 个题材

**2. FeatureBuilderV2**（`recall/top10_exploration/data/feature_builder_v2.py`）

替换 FeatureBuilder，使用 LocalSectorLoader：

```python
class FeatureBuilderV2:
    def __init__(self):
        self.sector_loader = LocalSectorLoader()  # 替换 SectorStrengthRanker
    
    def build_left_tower(self, trade_date: str, universe: List[str]) -> LeftTowerFeatures:
        # 分别计算行业和题材的多周期强度
        multi_period_industry = self.sector_loader.compute_multi_period_strength(
            trade_date, periods, sector_type="industry"
        )
        multi_period_theme = self.sector_loader.compute_multi_period_strength(
            trade_date, periods, sector_type="theme"
        )
    
    def build_right_tower_batch(self, trade_date: str, stock_codes: List[str]) -> List[RightTowerFeatures]:
        for code in stock_codes:
            # 从 LocalSectorLoader 获取个股的行业/题材
            industries = self.sector_loader.get_stock_industries(code)
            themes = self.sector_loader.get_stock_themes(code)
            # 找不到时返回 None，上层给默认向量
```

**接口兼容性**：
- build_left_tower / build_right_tower_batch / build_date_ctx 接口与旧版完全相同
- 输出的数据结构（LeftTowerFeatures / RightTowerFeatures）与旧版完全相同
- 复用 to_left_tower_arrays / to_right_tower_arrays（来自 feature_builder.py）

**3. preprocess_to_binary_topk_v2.py**（`recall/top10_exploration/data/preprocess_to_binary_topk_v2.py`）

使用 FeatureBuilderV2 的预处理脚本：

```python
from recall.top10_exploration.data.feature_builder_v2 import FeatureBuilderV2

builder = FeatureBuilderV2()
left_features = builder.build_left_tower(trade_date, universe)
right_features = builder.build_right_tower_batch(trade_date, stock_codes)
# 输出 .npy 文件，格式与旧版完全相同
```

**输出格式兼容性**：
- 二进制缓存目录结构与旧版完全相同
- .npy 文件格式与旧版完全相同
- dataset.py / 训练脚本无需修改

#### 验证结果

**无 QMT 环境下的验证**（已通过）：

1. **板块成员数据加载** ✓
   - 加载 361 个行业板块，238 个题材板块
   - SW2/CSRC 前缀识别 100% 正确（无其他前缀）

2. **个股行业/题材查询** ✓
   ```
   600519（贵州茅台）：
     行业: ['SW2白酒', 'SW2白酒及权', 'CSRC1制造业', 'CSRC2酒、饮料和精制茶制造业']
     题材: ['沪证A50成分股', '融资融券标的']
   
   000001（平安银行）：
     行业: ['SW2股份制银行', 'SW2股份制银行及权', 'CSRC1金融业', 'CSRC2货币金融服务']
     题材: ['科技金融']
   
   300750（宁德时代）：
     行业: None（stock_pools.json 中没有该股票）
     题材: ['智能汽车', '智能驾驶', '动态调整概念', ...]（共8个）
   ```

3. **FeatureBuilderV2 实例化** ✓
   - 成功创建实例，sector_loader 类型正确

4. **preprocess_to_binary_topk_v2 导入** ✓
   - 所有依赖模块正常导入

**逻辑推理验证**（Industry embedding 全零问题已修复）：

1. 新版硬编码使用 "SW2" 和 "CSRC" 前缀 ✓
2. 从本地文件 stock_pools.json 读取（不依赖 xtdata） ✓
3. 测试验证：成功识别 361 个行业板块 ✓
4. 测试验证：个股查询返回正确的行业列表 ✓
5. FeatureBuilderV2.build_left_tower() 会调用 compute_multi_period_strength(sector_type="industry") ✓
6. 只要行情数据可用（QMT），top_industries(5) 就会返回非空列表
7. to_left_tower_arrays() 会将这些行业名称转为非零 embedding

**结论**：新版代码从逻辑上已修复 industry embedding 全零问题。

详见：
- `recall/top10_exploration/data/DATA_LOADING_FIX_SUMMARY.md`（修复总结）
- `recall/top10_exploration/data/VERIFICATION_WITHOUT_QMT.md`（无 QMT 环境验证）
- `recall/top10_exploration/data/INTEGRATION_GUIDE_v2.md`（集成指南）

#### 使用方法

**预处理验证集（测试用，需要 QMT 环境）**：

```bash
cd /d/tool/pycharm_workspace/Hephaestus-Forge

# 只处理验证集前 3 天（快速验证）
python -c "
from recall.top10_exploration.config import get_top10_config
cfg = get_top10_config()
dates = cfg.dates.val_dates[:3]
with open('val_dates_test.txt', 'w') as f:
    for d in dates:
        f.write(d + '\n')
"

python -m recall.top10_exploration.data.preprocess_to_binary_topk_v2 val_dates_test.txt
```

**预处理完整数据集（需要 QMT 环境）**：

```bash
# 训练集
python -m recall.top10_exploration.data.preprocess_to_binary_topk_v2

# 验证集（创建日期文件）
python -c "
from recall.top10_exploration.config import get_top10_config
cfg = get_top10_config()
with open('val_dates_all.txt', 'w') as f:
    for d in cfg.dates.val_dates:
        f.write(d + '\n')
"
python -m recall.top10_exploration.data.preprocess_to_binary_topk_v2 val_dates_all.txt
```

**验证预处理结果**：

```bash
# 使用诊断脚本检查新数据
python -m recall.top10_exploration.training.diagnose_sector_strength_cache

# 预期结果：
# - industry_emb 不再全零（如果行情数据可用）
# - theme_emb 可能仍然跨 period 相同（市场数据特性）
```

#### 相关文件

**新增文件**：
- `recall/top10_exploration/data/local_sector_loader.py`（本地板块数据加载器）
- `recall/top10_exploration/data/feature_builder_v2.py`（使用 LocalSectorLoader 的特征构建器）
- `recall/top10_exploration/data/preprocess_to_binary_topk_v2.py`（使用 FeatureBuilderV2 的预处理脚本）
- `recall/top10_exploration/data/test_local_sector_loader_only.py`（测试脚本，不需要 QMT）
- `recall/top10_exploration/data/test_feature_builder_v2.py`（测试脚本，需要 QMT）
- `recall/top10_exploration/data/test_preprocess_v2_minimal.py`（最小化测试脚本）
- `recall/top10_exploration/data/INTEGRATION_GUIDE_v2.md`（集成指南）
- `recall/top10_exploration/data/DATA_LOADING_FIX_SUMMARY.md`（修复总结）
- `recall/top10_exploration/data/VERIFICATION_WITHOUT_QMT.md`（无 QMT 环境验证报告）

**参考文件**（只读）：
- `recall/top10_exploration/data/feature_builder.py`（旧版特征构建器）
- `recall/top10_exploration/data/sector_strength.py`（旧版板块强度计算）
- `recall/top10_exploration/data/preprocess_to_binary_topk.py`（旧版预处理脚本）
- `recall/top10_exploration/training/INVESTIGATION_SUMMARY_theme_identical.md`（问题调查报告）

---

## 通用训练和推理

### 内存占用测试

```bash
# 1. 运行轻量级训练（测试）
python train_lightweight.py

# 2. 如果成功，运行内存高效版本
python main_efficient.py --mode train --data_path "D:/tool/dataset/source_data/train_data" --max_samples 500000

# 3. 监控内存使用
python monitor_memory.py

# 4. 逐步增加数据量
python main_efficient.py --mode train --data_path "D:/tool/dataset/source_data/train_data" --max_samples 1000000
```

### 联合训练

```bash
python main_efficient.py --mode train \
    --data_path "D:/tool/dataset/source_data/train_data" \
    --batch_size 64 \
    --epochs 20 \
    --max_samples 100000
```

### 单独训练

```bash
# 单独训练多目标预测
python main_separate.py --mode predictor \
    --data_path "D:/tool/dataset/source_data/train_data" \
    --batch_size 64 \
    --epochs 50 \
    --output_dir ./output_predictor

# 单独训练组合优化模型
python main_separate.py --mode portfolio \
    --data_path "D:/tool/dataset/source_data/train_data" \
    --predictor_model ./output/training/checkpoints/best_predictor_model.pth \
    --batch_size 64 \
    --epochs 100 \
    --output_dir ./output_portfolio

# 同时训练2个模型
python main_separate.py --mode both \
    --data_path "D:/tool/dataset/source_data/train_data" \
    --batch_size 64 \
    --epochs 50 \
    --output_dir ./output_both
```

### 推理

```bash
# 基本推理
python inference.py \
    --predictor_model ./output/training/checkpoints/best_predictor_model.pth \
    --portfolio_model ./output/training/checkpoints/final_portfolio_model.pth \
    --test_data ./test_stocks.csv

# 使用配置文件
python inference/predictor_inference.py \
    --model "./artifacts/checkpoints/best_predictor_model.pth" \
    --config "config/business/recall/config.yaml" \
    --input "./data/test_data.csv" \
    --output "./output/predictions.json"

# 带回测的推理
python inference/predictor_inf.py \
    --model "./artifacts/checkpoints/best_predictor_model.pth" \
    --config "config/business/recall/config.yaml" \
    --data_dir "D:/tool/dataset/source_data/inference_data/" \
    --output "./output/2025_backtest" \
    --batch_size 128 \
    --device cuda \
    --scalers ./artifacts/checkpoints/predictor_scalers.pkl \
    --run_backtest \
    --weights ./artifacts/checkpoints/best_adaptive_weights.pkl
```

### 多目标预测模型回测

#### 示例1：使用默认参数进行2025年回测

```bash
python inference/predictor_inference.py \
    --model "./artifacts/checkpoints/best_predictor_model.pth" \
    --config "config/business/recall/config.yaml" \
    --data_dir "D:/tool/dataset/source_data/inference_data/" \
    --output "./output/2025_backtest" \
    --batch_size 128 \
    --device cuda \
    --scalers ./artifacts/checkpoints/predictor_scalers.pkl \
    --run_backtest
```

#### 示例2：指定回测日期范围和参数

```bash
python inference/predictor_inference.py \
    --model "./artifacts/checkpoints/best_predictor_model.pth" \
    --config "config/business/recall/config.yaml" \
    --data_dir "./data" \
    --output_dir "./output/2025_backtest_q1" \
    --start_date "2025-01-01" \
    --end_date "2025-03-31" \
    --top_n 5 \
    --threshold 0.6 \
    --initial_capital 500000
```

#### 示例3：使用不同的信号策略

```bash
python inference/predictor_inference.py \
    --model "./artifacts/checkpoints/best_predictor_model.pth" \
    --config "config/business/recall/config.yaml" \
    --data_dir "./data" \
    --output_dir "./output/2025_intraday" \
    --signal_strategy "intraday" \
    --top_n 15 \
    --threshold 0.7
```

#### 示例4：指定标准化器和行业映射路径

```bash
python inference/predictor_inference.py \
    --model "./artifacts/checkpoints/best_predictor_model.pth" \
    --config "config/business/recall/config.yaml" \
    --data_dir "./data" \
    --output_dir "./output/2025_backtest_full" \
    --scaler_path "./artifacts/checkpoints/feature_scalers.pkl" \
    --sector_map_path "./artifacts/checkpoints/sector_to_idx.pkl"
```

#### 示例5：使用CPU进行推理（如果没有GPU）

```bash
python inference/predictor_inference.py \
    --model "./artifacts/checkpoints/best_predictor_model.pth" \
    --config "config/business/recall/config.yaml" \
    --data_dir "./data" \
    --output_dir "./output/2025_backtest" \
    --device "cpu"
```

---

## 数据预处理

### 训练集 JSONL 转二进制文件

```bash
python data/preprocess_to_binary.py \
    --data_dir D:\tool\dataset\source_data\train_data \
    --output_dir D:\tool\dataset\source_data\train_data_binary_cache \
    --config config/business/recall/config.yaml \
    --drop_shared_features
```

### 推理数据集 JSONL 转二进制文件

```bash
python data/preprocess_infer_to_binary.py \
    --infer_jsonl D:/tool/dataset/feature_data/train_targets_20260324.jsonl \
    --seq_len 20 \
    --history_jsonl_dir D:/tool/dataset/feature_data/ \
    --meta_file D:/tool/dataset/source_data/train_data_binary_cache/meta.pkl \
    --output_dir D:/tool/dataset/source_data/infer_data_binary_cache
```

### 从二进制文件训练

```powershell
Start-Process -FilePath "D:\tool\pyclient\python396\python.exe" `
    -ArgumentList "main_separate.py --mode predictor --data_path D:/tool/dataset/source_data/train_data_binary_cache --batch_size 5120 --epochs 10 --output_dir ./output_predictor --config config/business/recall/config.yaml" `
    -WorkingDirectory "D:\tool\pycharm_workspace\Hephaestus-Forge\" `
    -WindowStyle Hidden `
    -RedirectStandardOutput "train.log" `
    -RedirectStandardError "train.err"
```

### 从二进制文件推理

```bash
python inference/infer_from_binary.py \
    --model_path D:/tool/pycharm_workspace/Hephaestus-Forge/checkpoints/best_predictor_model.pth \
    --meta_file D:/tool/dataset/source_data/train_data_binary_cache/meta.pkl \
    --data_dir D:/tool/dataset/source_data/infer_data_binary_cache \
    --config config/business/recall/config.yaml \
    --output_dir D:/tool/pycharm_workspace/Hephaestus-Forge/inference_results \
    --batch_size 128
```

---

## Windows 进程管理

### 查询进程

```powershell
# 列出所有 Python 进程
Get-Process python* | Format-List *

# 查看指定进程的命令行
Get-CimInstance Win32_Process -Filter "ProcessId = 67512" | 
    Format-List Name, ProcessId, CommandLine
```

### 终止进程

```powershell
# 基本用法（发送终止信号，允许进程清理）
Stop-Process -Id 41860

# 如果进程无响应，强制终止（立即结束）
Stop-Process -Id 67512 -Force
```

### 后台启动训练流程

```powershell
Start-Process -FilePath "D:\tool\pyclient\python396\python.exe" `
    -ArgumentList "main_separate.py --mode predictor --data_path D:/tool/dataset/source_data/train_data --batch_size 64 --epochs 20 --output_dir ./output_predictor --config config/business/recall/config.yaml" `
    -WorkingDirectory "D:\tool\pycharm_workspace\Hephaestus-Forge\" `
    -WindowStyle Hidden `
    -RedirectStandardOutput "train.log" `
    -RedirectStandardError "train.err"
```

---

## 配置文件

主配置文件：`config/business/recall/config.yaml`

模型配置：
- `recall/top10_exploration/config.py`（双塔模型配置）
- `conf/config/architecture/legacy/config.ini`（通用配置）

---

## 许可证

本项目遵循 MIT 许可证。
