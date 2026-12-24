# 24小时执行检查清单

## ✅ 已完成（2026-10-02）

### 核心成果
- [x] 发现板块偏好bug（科创板96.4%）
- [x] 实现hybrid策略（科创板→20%）
- [x] 集成到生产代码
- [x] 验证通过（9月数据）
- [x] 自动运行已配置（每天20:11）

### v14实验准备
- [x] Margin Ranking Loss脚本
- [x] 分类改造脚本
- [x] 大模型脚本
- [x] 统一启动器
- [x] 数据路径修复到v9
- [x] 文档完整

---

## ⏳ 待执行（按时间顺序）

### 立即（当Bash恢复）

**优先级1: 启动v14训练**
```bash
cd D:/tool/pycharm_workspace/Hephaestus-Forge
python run_v14_experiments.py > v14_experiments.log 2>&1 &
```

预计：2-6小时完成所有实验

**检查进度**:
```bash
tail -f v14_experiments.log
```

---

### 明天早上第一件事（2026-10-03 09:00）

**任务1: 检查hybrid自动运行**
```bash
# 查看运行日志
tail -100 logs/daily_update_20261002.log

# 检查最新预测
tail -20 inference_results/all_predictions.csv | grep 20261002

# 验证板块分布
python -c "
import pandas as pd
from collections import Counter
from inference.sector_neutral_selection import select_top_n_sector_neutral

def get_board(code):
    if code.endswith('.SH'):
        return 'STAR' if code.startswith('688') else 'MAIN_SH'
    return 'GEM' if code.startswith('300') else 'MAIN_SZ'

df = pd.read_csv('artifacts/inference_results/all_predictions.csv')
latest = df[df['date'] == df['date'].max()]
top10 = select_top_n_sector_neutral(latest, n=10)
boards = [get_board(s) for s in top10['stock_code']]
counts = Counter(boards)

print(f'Date: {latest[\"date\"].iloc[0]}')
print(f'STAR: {counts.get(\"STAR\", 0)}/10')
print(f'Status: {\"PASS\" if counts.get(\"STAR\", 0) <= 2 else \"FAIL\"}')
"
```

**预期结果**: 
- 科创板 ≤ 2只
- 如果PASS → hybrid策略成功
- 如果FAIL → 排查问题

---

**任务2: 检查v14训练结果**
```bash
# 查看完整日志
cat v14_experiments.log

# 或查看各实验结果
tail -50 v14a_margin_ranking_training.log
tail -50 v14b_classification_training.log
tail -50 v14c_large_model_training.log
```

**成功标准**:
- 任一实验Spearman > 0.08 ✓
- Spearman > 0.0583但<0.08 → 部分成功
- 全部<0.0583 → 失败

---

### 根据v14结果的后续行动

#### 场景A: 有实验成功（Spearman > 0.08）

1. **完整评估最佳实验**
```python
# 加载最佳模型
import torch
from recall.top10_exploration.models.two_tower_model_v7 import TwoTowerRankerV7
from recall.top10_exploration.config import get_top10_config

cfg = get_top10_config()
model = TwoTowerRankerV7(cfg)

# 假设v14a最好
checkpoint = torch.load('artifacts/checkpoints/v14_margin_ranking/best_model.pt')
model.load_state_dict(checkpoint['model_state_dict'])

print(f'Best Spearman: {checkpoint["spearman"]:.4f}')
```

2. **完整验证集评估**
   - 计算Capture
   - 按日期分析
   - 对比v12

3. **决定是否切换**
   - 如果显著优于v12 → 准备部署
   - 如果略优 → 继续优化

---

#### 场景B: 部分成功（0.0583 < Spearman < 0.08）

**分析哪个方向最有潜力**:
- Margin Ranking接近0.07 → 调参继续
- 分类接近0.07 → 调整分类阈值
- 大模型接近0.07 → 训练更多epochs

**快速优化**:
```python
# 示例：如果Margin Ranking是0.07，调整margin参数
# 修改train_v14_margin_ranking_fixed.py
# margin=0.05 → margin=0.03或0.10
# 重新训练
```

---

#### 场景C: 全部失败（Spearman < 0.0583）

**立即切换到备选方案**:

**方案1: Multi-horizon预测**（优先，3小时）
同时预测T+2, T+5, T+10，加权组合

**方案2: Contrastive Learning**（4小时）
Pairwise对比学习，"好股票vs坏股票"

**方案3: Transformer架构**（6小时）
用Transformer替换MLP

**方案4: 直接用v12**（如果时间不够）
v12虽然Spearman弱但Capture可用

---

### 下午工作（根据上午结果）

**如果hybrid和v14都成功**:
- [ ] 准备部署文档
- [ ] 测试完整pipeline
- [ ] 记录最终结果

**如果需要继续优化**:
- [ ] 执行备选方案
- [ ] 并行测试多个方向
- [ ] 快速迭代

---

## 📊 成功指标

### 最低要求（必达）
- [x] Hybrid策略上线
- [ ] 板块分布正常（科创板<30%）
- [ ] Capture > 10%
- [ ] Spearman > 0.08

### 理想目标
- [ ] Capture > 15%
- [ ] Spearman > 0.10
- [ ] 回撤 < 15%

---

## 🚨 风险点

1. **Bash命令持续不可用**
   - 备选：使用其他工具执行
   - 或等待恢复

2. **v14全部失败**
   - 已准备备选方案
   - 最坏情况用v12

3. **Hybrid策略实盘失效**
   - 排查代码
   - 修复并重新测试

---

## 📝 记录要求

每个里程碑完成后更新：
- [ ] 更新MEMORY.md
- [ ] 记录关键数据
- [ ] 保存最终模型
- [ ] 写总结文档

---

## ⏰ 时间预算

**已用**: ~8小时（发现问题→实现→验证→准备v14）

**剩余**: Day 2-5（4天）

**预计**:
- v14训练: 2-6小时
- 验证分析: 2小时
- 备选方案（如需）: 4-8小时
- 部署准备: 2小时

**缓冲**: 充足

---

**当前状态**: 准备就绪，等待执行

**下一个检查点**: Bash恢复后立即启动v14训练

**最后更新**: 2026-10-02 深夜
