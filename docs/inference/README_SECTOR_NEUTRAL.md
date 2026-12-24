# Sector-Neutral Selection Guide

## 问题

生产模型存在严重的科创板偏好bug：
- 科创板只占市场16.5%，但占Top-10选股的**96.4%**
- 原因：科创板标准差大，极端高分股票占据Top-10
- 风险：流动性差、波动大、集中度过高

## 解决方案

已集成**Hybrid板块中性化策略**到 `generate_all_predictions.py`：
- 科创板占比：96.4% → **20%**
- 添加 `board` 和 `score_normalized` 列到输出CSV

---

## 使用方法

### 1. 生成预测（自动运行）

`generate_all_predictions.py` 已自动添加板块中性化列：

```bash
python generate_all_predictions.py \
  --data_dir D:/tool/dataset/quant_data \
  --feature_dir D:/tool/dataset/feature_data \
  --model_path checkpoints/best_predictor_model.pth \
  --meta_file D:/tool/dataset/source_data/train_data_binary_cache/meta.pkl \
  --config_file ../conf/config.ini \
  --output all_predictions.csv \
  --start_date 2026-10-01 \
  --end_date 2026-10-02
```

输出CSV包含：
- `stock_code`
- `date`
- `composite_score` (原始分数)
- `board` (板块：STAR/MAIN_SH/MAIN_SZ/GEM)
- `score_normalized` (板块内z-score标准化分数)
- `pred_*` (各预测目标)

### 2. 选择Top-10（强制执行quota）

**重要：不要直接用 `composite_score` 或 `score_normalized` 排序！**

必须使用 `select_top_n_sector_neutral()` 强制执行板块quota：

```python
import pandas as pd
from inference.sector_neutral_selection import select_top_n_sector_neutral

# 加载预测
df = pd.read_csv('artifacts/inference_results/all_predictions.csv')

# 选择某天
df_day = df[df['date'] == 20261002]

# 正确方法：强制执行quota
top10 = select_top_n_sector_neutral(
    df_day,
    n=10,
    max_star_ratio=0.2  # 科创板最多20%
)

print(top10[['stock_code', 'board', 'score_normalized']])
```

### 3. 错误方法（不要这样做）

```python
# ❌ 错误：直接排序仍会选中过多科创板
top10_wrong = df_day.nlargest(10, 'composite_score')  # 可能100%科创板

# ❌ 错误：即使用normalized score也不行
top10_wrong = df_day.nlargest(10, 'score_normalized')  # 可能80%科创板

# ✅ 正确：使用select_top_n_sector_neutral
top10_correct = select_top_n_sector_neutral(df_day, n=10, max_star_ratio=0.2)
```

---

## 验证结果

### Before (buggy)
```
2026-09-21 Top-10:
  STAR: 10/10 (100%)
  MAIN_SH: 0/10
  MAIN_SZ: 0/10
```

### After (fixed)
```
2026-09-21 Top-10:
  STAR: 2/10 (20%)
  MAIN_SH: 2/10 (20%)
  MAIN_SZ: 6/10 (60%)
```

---

## 回测脚本更新

所有使用 `all_predictions.csv` 的回测脚本需要更新选股逻辑：

```python
# 旧代码
for date in dates:
    day_df = df[df['date'] == date]
    top10 = day_df.nlargest(10, 'composite_score')  # ❌ buggy
    # ... 计算收益

# 新代码
from inference.sector_neutral_selection import select_top_n_sector_neutral

for date in dates:
    day_df = df[df['date'] == date]
    top10 = select_top_n_sector_neutral(day_df, n=10)  # ✅ fixed
    # ... 计算收益
```

---

## 技术细节

### Hybrid策略原理

1. **板块分类**：
   - STAR (688xxx.SH): 科创板
   - MAIN_SH (60xxxx.SH): 主板上海
   - MAIN_SZ (00xxxx.SZ): 主板深圳
   - GEM (300xxx.SZ): 创业板

2. **Z-score标准化**（板块内）：
   ```
   score_normalized = (composite_score - mean_板块) / std_板块
   ```
   目的：消除板块间分数尺度差异

3. **Quota强制执行**：
   - 科创板：选前2只（20%）
   - 其他板块：选前8只（80%）
   - 最终按normalized score排序

### 为什么需要强制quota？

即使做了z-score标准化，如果科创板的normalized score普遍高于其他板块，仍会被过度选择。强制quota确保板块分散。

---

## FAQ

**Q: 为什么不在 `generate_all_predictions.py` 里直接选Top-10？**

A: 因为CSV用于多种用途（回测、分析、可视化），不同场景可能选不同数量。保持全市场预测+添加必要列，由下游决定如何选择。

**Q: 可以调整quota吗？**

A: 可以。`max_star_ratio=0.2` 表示科创板最多20%。可以改为0.3（30%）或0.1（10%）。

**Q: 如果某个板块股票不足怎么办？**

A: `select_top_n_sector_neutral()` 会自动处理。如果科创板只有1只可选，会选1只，剩余9只从其他板块选。

**Q: 对收益有什么影响？**

A: 理论上：
- 如果科创板高分是真实信号 → Capture可能略降（但风险显著降低）
- 如果科创板高分是噪音 → Capture可能提升 + Spearman提升

实盘验证后会有明确答案。

---

## 监控

建议每天检查Top-10的板块分布：

```python
import pandas as pd
from collections import Counter

def get_board(code):
    if code.endswith('.SH'):
        return 'STAR' if code.startswith('688') else 'MAIN_SH'
    elif code.endswith('.SZ'):
        return 'GEM' if code.startswith('300') else 'MAIN_SZ'
    return 'OTHER'

df = pd.read_csv('artifacts/inference_results/all_predictions.csv')
latest_date = df['date'].max()
df_day = df[df['date'] == latest_date]

# 使用sector-neutral选择
from inference.sector_neutral_selection import select_top_n_sector_neutral
top10 = select_top_n_sector_neutral(df_day, n=10)

boards = [get_board(s) for s in top10['stock_code']]
counts = Counter(boards)

print(f"Date: {latest_date}")
print(f"Board distribution: {dict(counts)}")
print(f"STAR ratio: {counts.get('STAR', 0)}/10 = {counts.get('STAR', 0)*10}%")

# 预期：STAR <= 2/10 (20%)
assert counts.get('STAR', 0) <= 2, "STAR board quota exceeded!"
```

---

## 相关文件

- `inference/sector_neutral_selection.py` - 核心模块
- `inference/generate_all_predictions.py` - 已集成
- `V13_PROGRESS_REPORT.md` - 完整问题分析和修复过程
- `inference_results/hybrid_top10_picks.csv` - 9月验证结果
