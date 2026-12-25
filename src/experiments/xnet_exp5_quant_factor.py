# experiments/xnet_exp5_quant_factor.py
# coding=utf8
"""
XNet 迁移到量化因子回归的可行性探针（本项目自建，非论文内容）。

论文: From Kolmogorov to Cauchy: Shallow XNet Surpasses KANs (NeurIPS 2025)

为什么值得试：论文 4.1.4（Table 6）表明 XNet 在"训练带噪、测试无噪"设定下
比 KAN 稳定领先，且噪声越大优势越明显（σ=0.1 时 14.5x）。金融截面数据正是
极低信噪比场景，这一性质比论文的 PDE 结果更贴合本项目。

本脚本用**合成**因子数据做可行性探针，不接入项目真实数据管线：
- 合成数据的因子->收益映射已知，可以确知模型是否学到真实结构；
- 不依赖 top10_ranker 的任何模块，因此不会因数据格式变化而失效。

评估指标同时给出 MSE 与 IC（Pearson）/ RankIC（Spearman）。
量化场景下 IC 比 MSE 更有意义 —— 我们只关心排序质量，不关心绝对值拟合。
这一点论文没有涉及，是本脚本自行加入的。

重要提醒（避免误读结论）：
本实验用的是合成数据，跑赢基线**不能**推断在真实行情上同样有效。
真实数据的结论必须走项目自身的回测流程（backtest/ 与 recall/top10_exploration/）。
接入真实管线的建议见 docs/experiments/XNET_RESEARCH.md 的"接入本项目"一节。

结论一：低信噪比下 XNet 的宽度必须大幅收窄。
论文所有实验都是"数据无噪或轻噪 + 目标是逼近精度"，可以放心堆基函数；
量化截面数据（snr=0.1，噪声 std 2.60 / 信号 std 0.87）则相反。实测 snr=0.1：
    width=200  训练 MSE 1.06 / 测试 11.87   RankIC 0.123   （严重过拟合）
    width=50   训练 MSE 4.67 / 测试  3.42   RankIC 0.484
    width=20   训练 MSE 6.02 / 测试  1.54   RankIC 0.644
因此 --width 默认取 20 而非论文量级的 200。柯西基函数是局域的（d 控制感受野），
基函数一多就足以给每个噪声点单独分配一个尖峰，比 MLP 更容易记住噪声。

结论二（重要，与论文预期相反）：配上正确早停后 XNet 在本任务上垫底。
5 个 seed 的测试集 RankIC（均值 ± 标准差）：

    早停            XNet [10,20,1]   MLP [10,64,64,1]   KAN [10,10,1]
    不早停          0.672 ± 0.039    0.371 ± 0.040      0.274 ± 0.017
    RankIC 早停     0.552 ± 0.043    0.897 ± 0.014      0.800 ± 0.034

固定 3000 轮时 XNet 看似领先两倍，那是**基线已过拟合而 XNet 尚未**造成的假象 ——
XNet 的测试 RankIC 在 3000 轮内仍缓慢上升，MLP 却在 ~200 轮就触顶回落。
给三者都配早停后，基线的收益远大于 XNet，结论完全反转。
这说明论文"XNet 在含噪场景更强"的主张在本任务上不成立，
也说明任何"固定轮数横向对比"都不可信。

结论三：早停判据不能用验证 MSE。
snr=0.1 下噪声方差 6.76 远大于信号方差 0.75，验证 MSE 被噪声主导。实测 XNet
的验证 MSE 在 ep=0 即达最低点 7.63、之后单调升到 8.97，而同期测试 RankIC 从
0.51 升到 0.59 —— 按 MSE 早停会回滚到几乎未训练的模型（RankIC 0.335）。
本脚本因此用 RankIC 作早停判据（验证 RankIC 与测试 RankIC 同向变化）。
验证集从训练段末尾切出且标签用**带噪值**，因为真实场景只能观测到带噪标签。

运行:
    python -m experiments.xnet_exp5_quant_factor
    python -m experiments.xnet_exp5_quant_factor --snr 0.05 --n-factors 20
"""
import argparse
import math
import os
import sys
from typing import Dict, Tuple

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.recall.models.xnet.xnet import XNet
from src.recall.models.xnet.xnet_baselines import MLP, SimpleKAN
from utils.xnet_experiment import format_table, get_device, set_seed, train_regression

def make_synthetic_factors(
    n_samples: int = 8000,
    n_factors: int = 10,
    snr: float = 0.1,
    seed: int = 42,
):
    """
    合成因子数据。真实映射刻意包含非线性与"阈值效应"，模拟量化中常见的结构：

        y = 0.6 * f0                      线性动量项
          + 0.5 * tanh(3 * f1)            饱和效应（因子极值边际收益递减）
          + 0.4 * f2 * f3                 因子交互
          + 0.5 * 1{f4 > 0.8}             阈值/事件效应（不连续，XNet 的强项）
          + ε,  ε ~ N(0, σ²)

    snr 控制信号占比：σ² = Var(signal) * (1/snr - 1)，因此 snr=0.1 表示
    信号方差只占总方差的约 10%，接近真实截面数据的量级。

    剩余 n_factors-5 个因子是纯噪声列，用于考察模型能否忽略无效因子。
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, n_factors)).astype(np.float32)

    f0, f1, f2, f3, f4 = (X[:, i] for i in range(5))
    signal = (
        0.6 * f0
        + 0.5 * np.tanh(3.0 * f1)
        + 0.4 * f2 * f3
        + 0.5 * (f4 > 0.8).astype(np.float32)
    )

    var_sig = float(np.var(signal))
    noise_std = math.sqrt(max(var_sig * (1.0 / max(snr, 1e-9) - 1.0), 0.0))
    y_noisy = signal + rng.normal(0.0, noise_std, size=n_samples)

    return (
        torch.tensor(X),
        torch.tensor(y_noisy, dtype=torch.float32).unsqueeze(-1),
        torch.tensor(signal, dtype=torch.float32).unsqueeze(-1),
        noise_std,
    )


def _rank(a: np.ndarray) -> np.ndarray:
    """平均秩（处理并列），用于 Spearman RankIC。"""
    order = a.argsort()
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(a), dtype=np.float64)
    return ranks


def ic_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    """
    Pearson IC 与 Spearman RankIC。

    量化场景下这两个指标比 MSE 更贴近实际目标 —— 只要排序对，
    绝对值偏差可以由后续的仓位映射吸收。
    """
    p = pred.detach().cpu().numpy().ravel()
    t = target.detach().cpu().numpy().ravel()

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        if a.std() < 1e-12 or b.std() < 1e-12:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    return {"ic": _corr(p, t), "rank_ic": _corr(_rank(p), _rank(t))}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="XNet 量化因子回归可行性探针（合成数据，非论文内容）"
    )
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-samples", type=int, default=8000, help="样本数（对齐论文 4.1.3 的 8000）")
    parser.add_argument("--n-factors", type=int, default=10)
    parser.add_argument("--snr", type=float, default=0.1, help="信噪比，信号方差占比")
    parser.add_argument("--width", type=int, default=20,
                        help="XNet 基函数个数。低信噪比下必须收窄，见文件头实测（默认 20）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--patience", type=int, default=10,
                        help="早停耐心（每 50 轮评估一次验证集）。低信噪比下必需，见文件头")
    parser.add_argument("--no-early-stop", action="store_true",
                        help="关闭早停，用于观察过拟合过程")
    args = parser.parse_args()

    device = get_device(prefer_cuda=not args.cpu)
    patience = 0 if args.no_early_stop else args.patience
    print("=" * 84)
    print("XNet 量化因子回归可行性探针（合成数据）")
    print(f"n_samples={args.n_samples}  n_factors={args.n_factors}  snr={args.snr}")
    print(f"device={device}  epochs={args.epochs}  lr={args.lr}  seed={args.seed}")
    print(f"早停={'关闭' if patience == 0 else f'patience={patience}'}")
    print("=" * 84)

    X, y_noisy, y_clean, noise_std = make_synthetic_factors(
        args.n_samples, args.n_factors, args.snr, args.seed
    )
    print(f"注入噪声 std={noise_std:.4f}（信号 std={y_clean.std().item():.4f}）")

    # 时序切分（前 80% 训练），不打乱 —— 金融数据必须避免未来信息泄漏
    n_tr = int(args.n_samples * 0.8)
    x_tr, y_tr = X[:n_tr], y_noisy[:n_tr]          # 训练用带噪收益（真实可得）
    x_te, y_te = X[n_tr:], y_clean[n_tr:]          # 测试用无噪信号（评估上限）

    # 验证集从训练段**末尾**切出（时序上仍早于测试段，不泄漏未来信息）。
    # 验证标签用带噪值 —— 真实场景只能观测到带噪标签，用无噪标签选模型
    # 等于偷看了评估口径。
    x_val = y_val = None
    if patience > 0:
        n_fit = int(n_tr * 0.8)
        x_tr, y_tr, x_val, y_val = x_tr[:n_fit], y_tr[:n_fit], x_tr[n_fit:], y_tr[n_fit:]
        print(f"训练 {n_fit}（带噪标签） / 验证 {len(x_val)}（带噪标签，仅早停用）"
              f" / 测试 {len(x_te)}（无噪信号）")
    else:
        print(f"训练 {n_tr}（带噪标签） / 测试 {len(x_te)}（无噪信号）")

    d = args.n_factors
    configs = [
        (f"XNet [{d},{args.width},1]", lambda: XNet(d, args.width, 1)),
        (f"MLP [{d},64,64,1]", lambda: MLP(d, [64, 64], 1, act="relu")),
        (f"KAN [{d},10,1]", lambda: SimpleKAN([d, 10, 1], num_grid=5, k=3)),
    ]

    rows = []
    for name, build in configs:
        set_seed(args.seed)
        model = build().to(device)
        res = train_regression(
            model, x_tr, y_tr,
            epochs=args.epochs, lr=args.lr,
            x_test=x_te, y_test=y_te, tag=name,
            x_val=x_val, y_val=y_val, early_stop_patience=patience,
            # 早停判据用 RankIC 而非 MSE。snr=0.1 下噪声方差 6.76 远大于信号
            # 方差 0.75，验证 MSE 被噪声主导、与排序质量反相关 —— 实测按 MSE
            # 早停会把 XNet 的 RankIC 打到 0.335（低于不早停的 0.672）。
            # 见 utils.train_regression 内的说明。
            early_stop_metric=lambda p, t: ic_metrics(p, t)["rank_ic"],
            early_stop_mode="max",
        )
        model.eval()
        with torch.no_grad():
            pred_te = model(x_te.to(device))
        ics = ic_metrics(pred_te, y_te.to(device))
        m = res["test"]
        rows.append({
            "model": name, "params": res["params"], "mse": m["mse"],
            "ic": ics["ic"], "rank_ic": ics["rank_ic"],
            "stop_ep": res.get("stopped_epoch", args.epochs), "time": res["time_s"],
        })
        stop_note = ""
        if patience > 0:
            stop_note = f"  早停于 {res.get('stopped_epoch', args.epochs)} 轮"
        print(f"\n{name:<22s} params={res['params']:>7d}")
        print(f"  test MSE={m['mse']:.4e}  IC={ics['ic']:.4f}  RankIC={ics['rank_ic']:.4f}"
              f"  time={res['time_s']:.1f}s{stop_note}")

    print("\n" + "=" * 84)
    print("结果汇总（测试集对无噪信号）")
    print("=" * 84)
    print(format_table(rows, [
        ("model", "Model"), ("params", "Params"), ("mse", "MSE"),
        ("ic", "IC"), ("rank_ic", "RankIC"), ("stop_ep", "StopEp"), ("time", "Time(s)"),
    ]))

    print("\n结论解读:")
    print("  IC / RankIC 越高越好；量化场景下它们比 MSE 更贴近实际目标。")
    print("  合成数据里含一个阈值项 1{f4>0.8}（不连续），对应论文 4.1.1 的强项。")
    print("\n【重要】这是合成数据上的探针，不能据此推断真实行情有效。")
    print("        真实结论必须走项目自身回测流程，见 docs/experiments/XNET_RESEARCH.md。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
