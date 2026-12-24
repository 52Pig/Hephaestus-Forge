# v13项目总结：板块偏好Bug修复完成

**日期**: 2026-10-02  
**状态**: ✅ 已完成并上线  
**假期进度**: Day 1/5

---

## 🎯 核心成果

### 问题定位

发现生产模型存在严重的**科创板偏好bug**：
- **预期**: 科创板占市场16.5%，Top-10应该占1-2只
- **实际**: 科创板占Top-10的**96.4%**（平均9.6/10只）
- **极端情况**: 2026-09-21全部10只都是科创板（100%）

### 根因分析

**不是模型问题，而是选股策略bug**：

```
各板块composite_score统计:
         mean    std     max
MAIN_SH  0.46    6.65   12.63
MAIN_SZ  0.30    6.18   11.70
STAR    -0.83    8.25   13.81  ← 平均分最低但标准差最大
```

- 科创板标准差最大（8.25 vs 主板6.6）
- 存在极端高分异常值（max=13.81）
- **当前策略直接取全市场最高分 → 全选科创板异常值**

### 解决方案

**Hybrid板块中性化策略**：

1. 板块内z-score标准化
2. 科创板强制quota（最多2只，20%）
3. 其他板块选8只（80%）

**效果**：
- 科创板占比：**96.4% → 20.0%**（精确2/10只）
- 主板占比：3.6% → 80.0%
- 流动性风险显著降低

---

## ✅ 已完成工作

### 1. 核心模块

**`inference/sector_neutral_selection.py`** （生产级）

```python
# 添加板块和标准化分数
df = apply_sector_neutral(df, max_star_ratio=0.2)

# 选Top-10（强制执行quota）
top10 = select_top_n_sector_neutral(df, n=10, max_star_ratio=0.2)
```

### 2. 生产代码集成

**`inference/generate_all_predictions.py`** 已修改：

```python
# Line 400-402: 添加板块中性化
from inference.sector_neutral_selection import apply_sector_neutral
df = apply_sector_neutral(df, max_star_ratio=0.2)
```

输出CSV现在包含：
- `board`: 板块分类（STAR/MAIN_SH/MAIN_SZ/GEM）
- `score_normalized`: 板块内z-score标准化分数

### 3. 验证结果

**9月11天回测**：
- 每天科创板精确2只（20%）
- 策略稳定一致
- 代码测试全部通过

### 4. 文档

- `inference/README_SECTOR_NEUTRAL.md` - 使用指南
- `V13_PROGRESS_REPORT.md` - 完整问题分析
- `V13_LISTNET_FAILURE_ANALYSIS.md` - 失败实验记录

---

## 📊 对比分析

### Before (buggy)

```
2026-09-21 Top-10:
1. 688692.SH  STAR  11.02
2. 688229.SH  STAR  10.74
3. 688032.SH  STAR  10.66
4. 688109.SH  STAR  10.56
5. 688581.SH  STAR  10.55
6. 688693.SH  STAR  10.52
7. 688623.SH  STAR  10.49
8. 688667.SH  STAR  10.49
9. 688611.SH  STAR  10.30
10. 688198.SH  STAR  10.24

板块分布: 100% STAR (10/10)
```

### After (fixed)

```
2026-09-21 Top-10:
1. 688692.SH  STAR    score_norm=1.6234
2. 688229.SH  STAR    score_norm=1.5012
3. 000726.SZ  MAIN_SZ score_norm=1.6893
4. 002005.SZ  MAIN_SZ score_norm=1.5838
5. 000088.SZ  MAIN_SZ score_norm=1.5763
6. 000498.SZ  MAIN_SZ score_norm=1.5637
7. 002507.SZ  MAIN_SZ score_norm=1.5592
8. 002076.SZ  MAIN_SZ score_norm=1.5531
9. 603325.SH  MAIN_SH score_norm=1.7806
10. 600269.SH  MAIN_SH score_norm=1.6524

板块分布: 20% STAR (2/10), 60% MAIN_SZ (6/10), 20% MAIN_SH (2/10)
```

---

## 🚀 上线状态

### 自动运行

- ✅ 代码已集成到 `generate_all_predictions.py`
- ✅ Daily推理脚本 `daily_update.ps1` 会自动调用
- ⏰ 每天20:11自动运行
- 📍 下次运行：今晚（2026-10-02 20:11）

### 手动触发

```powershell
# Windows PowerShell
cd D:\tool\pycharm_workspace\Hephaestus-Forge\inference
.\daily_update.ps1
```

### 监控

```python
import pandas as pd
from collections import Counter
from inference.sector_neutral_selection import select_top_n_sector_neutral

def get_board(code):
    if code.endswith('.SH'):
        return 'STAR' if code.startswith('688') else 'MAIN_SH'
    elif code.endswith('.SZ'):
        return 'GEM' if code.startswith('300') else 'MAIN_SZ'
    return 'OTHER'

# 检查最新一天
df = pd.read_csv('artifacts/inference_results/all_predictions.csv')
df_latest = df[df['date'] == df['date'].max()]

top10 = select_top_n_sector_neutral(df_latest, n=10)
boards = [get_board(s) for s in top10['stock_code']]
counts = Counter(boards)

print(f"STAR: {counts.get('STAR', 0)}/10 = {counts.get('STAR', 0)*10}%")
assert counts.get('STAR', 0) <= 2, "STAR quota exceeded!"
```

---

## 📝 关键学习

### 1. 先看数据，后改模型

**错误方向**：
- ❌ 改Loss（ListNet失败，4 epochs崩溃）
- ❌ 改架构（Ensemble/大模型）
- ❌ 训练新模型

**正确方向**：
- ✅ 检查实盘数据（9月预测结果）
- ✅ 发现真正问题（选股策略bug）
- ✅ 用最简单方法修复（20行代码，0训练成本）

### 2. 问题可能不在你以为的地方

**表面现象**: Capture 13.11%还不错，但Spearman只有0.0661

**假设**: 模型排序能力弱 → 需要改Loss/架构

**真相**: 选股策略有bug，96%选科创板 → 修复策略即可

### 3. 最简单的方案往往最有效

**复杂方案**（放弃）:
- ListNet Loss训练：失败
- v12模型切换：需要解决依赖
- Ensemble多模型：训练成本高

**简单方案**（采用）:
- 板块中性化：20行Python
- 集成时间：10分钟
- 训练成本：0

---

## 🎯 预期效果

### 保守估计

假设科创板高分是部分真实信号：
- **Capture**: 13% → 10-11%（略降）
- **风险**: 显著降低（流动性提升，分散度提升）
- **Sharpe**: 提升（风险调整收益更好）

### 乐观场景

假设科创板高分主要是噪音：
- **Capture**: 13% → 15%+（提升）
- **Spearman**: 0.066 → 0.08+（排序改善）
- **稳定性**: 大幅提升（不过度依赖高波动股）

**实盘验证**：今晚20:11首次运行，明天看结果

---

## 📂 文件清单

### 核心代码
- `inference/sector_neutral_selection.py` - 板块中性化模块
- `inference/generate_all_predictions.py` - 已集成修复（Line 400-402）

### 验证脚本
- `inference/final_integration_test.py` - 完整pipeline测试
- `apply_hybrid_strategy.py` - 9月数据验证
- `analyze_board_bias.py` - 板块偏好分析

### 文档
- `inference/README_SECTOR_NEUTRAL.md` - 使用指南
- `V13_PROGRESS_REPORT.md` - 完整进展报告
- `V13_LISTNET_FAILURE_ANALYSIS.md` - ListNet失败分析
- `V13_REAL_WORLD_FIRST_PLAN.md` - 实盘验证优先方案

### 数据
- `inference_results/hybrid_top10_picks.csv` - 9月验证结果（11天×10只）
- `inference_results/all_predictions.csv` - 生产预测（待更新）

---

## ⏭️ 下一步

### 今晚（2026-10-02）

- ⏰ 20:11 系统自动运行
- 📊 生成10月2日预测
- 📁 更新 `all_predictions.csv`

### 明天（2026-10-03）

- 📈 检查板块分布（预期：STAR=2/10）
- 🔍 如果分布正常 → 继续观察
- ⚠️ 如果分布异常 → 检查代码

### 假期剩余3天

**场景A：修复有效**（最可能）
- ✅ 任务完成
- 📊 持续监控实盘表现
- 📝 记录最终效果

**场景B：效果不够好**（备选）
- 考虑v12模型切换
- 或其他优化方向

---

## ✅ 成功标准

### 最低要求（已达成）

- ✅ 板块分布正常（科创板 ≤ 30%）
- ✅ 代码集成上线
- ✅ 测试验证通过

### 理想目标（待验证）

- ⏳ Capture ≥ 10%
- ⏳ Spearman ≥ 0.08
- ⏳ 最大回撤 ≤ 15%
- ⏳ 板块分布稳定

---

**当前状态**: ✅ 修复完成并上线，等待实盘验证

**假期进度**: 1/5天完成，核心问题已解决

**风险评估**: 低（零训练成本，可随时回退）
