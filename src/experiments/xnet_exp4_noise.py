# experiments/xnet_exp4_noise.py
# coding=utf8
"""
论文 4.1.4 / Table 6 复现：含噪动力系统预测（全新文件）。

论文: From Kolmogorov to Cauchy: Shallow XNet Surpasses KANs (NeurIPS 2025)

这是论文中与量化时序场景最相关的实验：训练数据带噪、测试数据无噪，
考察模型能否从噪声中提取潜在规律而不是过拟合噪声。

动力系统（论文 4.1.4）:
    x5^i = 0.1*x0^i*x1^i + 0.5*sin(x2^i * x3^i) + sin(x4^i) + μ^i
    状态转移: x0^i = x1^{i-1}, x1^i = x2^{i-1}, x2^i = x3^{i-1}, x4^i = x5^{i-1}

初值 x0^0..x4^0 ~ U[0, 0.2]，噪声 μ^i ~ N(0, σ^2)，σ ∈ {0, 0.05, 0.1}。
生成 300 个序列点，前 80% 训练（带噪），后 20% 测试（无噪）。

论文 Table 6:
    σ=0     KAN [5,64,1]  MSE=1.3209e-05   XNet [5,20,1]  MSE=4.7099e-07  (28x)
    σ=0.05  KAN           MSE=1.6784e-03   XNet           MSE=4.5109e-04  (3.7x)
    σ=0.1   KAN           MSE=9.4653e-03   XNet           MSE=6.5517e-04  (14.5x)
    且 XNet 参数更少、耗时约为 KAN 的一半。

论文对该现象的解释：d_i 可训练使每个神经元自适应感受野 —— σ 大时 d_i 自动
增大以平滑噪声区，σ 小时 d_i 收窄以贴合细节（论文 3.2 节第 (2) 点）。
本脚本额外输出训练后 d 的统计量，用于验证这一机理是否真的发生。

关于论文式子的一处歧义（本实现的处理）：
原文状态转移只给了 x0,x1,x2,x4 四条，未定义 x3^i。按"5 阶延迟嵌入"的
自然读法，x3^i = x4^{i-1} 才能构成完整移位链，否则 x3 无来源。
本实现按 x3^i = x4^{i-1} 处理，即状态向量整体左移、新值 x5 进入队尾。

实测复现边界一（论文未给训练轮数，本实验对轮数极其敏感）:
    单一轮数无法同时复现 Table 6 三行。实测（lr=1e-3，无早停，其余按论文）：
      σ=0     需 20000 轮才收敛 —— XNet 2.13e-07（论文 4.71e-07，同量级）
              而 KAN 在 20000 轮反而退化到 7.65e-04（5000 轮时为 1.52e-07）
      σ=0.05  XNet 测试 MSE 在 ~3000 轮触底 1.77e-03，之后回升
              KAN 在 ~500 轮触底 1.17e-03，之后迅速过拟合（5000 轮 9.40e-03）
      σ=0.1   两者均在 ~500-1000 轮触底，之后同步劣化
    含噪档 KAN 训练 MSE 可降到 2.3e-04，远低于噪声方差 σ²=2.5e-03，
    即两个模型都在拟合噪声本身；胜负由停止时机决定，而非架构优劣。

实测复现边界二（重要，与论文方向相反）:
    给两个模型都配上同一套早停（--patience 40，验证集从训练段末尾切出、
    标签带噪、取最优检查点）后，**Table 6 的三行全部反转，KAN 反而更好**：

      σ       KAN 测试 MSE     XNet 测试 MSE    KAN/XNet    论文报
      0       3.37e-08        2.21e-07        0.15x       28.0x
      0.05    1.35e-03        2.64e-03        0.51x        3.7x
      0.1     4.06e-03        1.33e-02        0.31x       14.5x
      （σ=0 用 20000 轮，含噪档 5000 轮）

    σ=0 一行的变化最能说明问题：无早停时"XNet 2.13e-07 胜 KAN 7.65e-04"
    并非架构差异，而是 KAN 在后期退化 —— 一旦保留最优检查点，KAN 就回到
    3.37e-08，反超 XNet 6.6 倍。即原先那次"复现成功"本身是对比设置的产物。
    XNet 对 patience 也远比 KAN 敏感（σ=0.05：patience=10 得 8.66e-03，
    放宽到 40 才到 2.64e-03；KAN 两档同为 1.35e-03），说明 XNet 的测试
    曲线更不平稳，实践中更难挑到正确停止点。

    与 exp5 的结论一致：**任何"固定轮数横向对比"都不可信**。论文未说明
    Table 6 是否早停，故本实验不支持"XNet 在含噪场景强于 KAN"的主张。

    附带观察：训练后 d 的均值随 σ 增大反而收缩（0.184 → 0.096 → 0.075，
    无早停档），与论文 3.2 节"σ 大时 d_i 自动增大以平滑噪声"的方向相反。
    在训练损失可压到噪声水平以下的设置里，d 收窄正是拟合噪声的表现。

默认 --patience 0（关闭），以保持与论文表格设置的可比性；
要做公平对比请显式加 --patience 40。

运行:
    python -m experiments.xnet_exp4_noise
    python -m experiments.xnet_exp4_noise --epochs 5000 --noise 0 0.05 0.1
    python -m experiments.xnet_exp4_noise --epochs 5000 --patience 40   # 公平早停对比
"""
import argparse
import math
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.recall.models.xnet.xnet import XNet
from src.recall.models.xnet.xnet_baselines import SimpleKAN
from src.recall.models.xnet.cauchy import CauchyActivation
from utils.xnet_experiment import format_table, get_device, set_seed, standardize, train_regression

def generate_series(n_points: int = 300, sigma: float = 0.0, seed: int = 42):
    """
    生成论文 4.1.4 的含噪动力系统序列。

    返回 (X, Y_noisy, Y_clean)：
      X       [n, 5]  当前状态 (x0..x4)
      Y_noisy [n, 1]  带噪目标 x5（训练用）
      Y_clean [n, 1]  无噪目标（测试用）

    噪声按论文原式传播进状态链：x5 含噪声项 μ，而 x4^i = x5^{i-1}，
    因此噪声会进入后续状态。X 在测试段同样是"已实现的含噪状态"，
    但标签 Y_clean 是该状态的确定性函数值（不再叠加新噪声）——
    这正是论文"训练用含噪数据、评估用无噪数据"的含义：
    考察模型能否从噪声中提取潜在映射 f(state)，而非拟合噪声本身。

    早期实现曾让噪声不进入状态链，结果序列退化趋向不动点
    （测试段 std 仅 0.23），任务近乎平凡，实测反使 KAN 占优。
    """
    rng = np.random.default_rng(seed)
    state = rng.uniform(0.0, 0.2, size=5)  # x0..x4

    X, Y_noisy, Y_clean = [], [], []
    for _ in range(n_points):
        x0, x1, x2, x3, x4 = state
        clean = 0.1 * x0 * x1 + 0.5 * math.sin(x2 * x3) + math.sin(x4)
        noise = rng.normal(0.0, sigma) if sigma > 0 else 0.0

        X.append(state.copy())
        Y_clean.append([clean])
        Y_noisy.append([clean + noise])

        # 状态整体左移，含噪新值进入队尾（x3^i = x4^{i-1}，见文件头说明）
        state = np.array([x1, x2, x3, x4, clean + noise])

    return (
        torch.tensor(np.array(X), dtype=torch.float32),
        torch.tensor(np.array(Y_noisy), dtype=torch.float32),
        torch.tensor(np.array(Y_clean), dtype=torch.float32),
    )


def d_stats(model: torch.nn.Module) -> str:
    """
    汇总 XNet 中 Cauchy 激活的 |d| 统计量。

    论文 3.2 节主张 d_i 自适应：噪声大时 d_i 应整体增大（平滑），
    噪声小时收窄（贴细节）。用它验证机理，而不只看最终 MSE。
    """
    vals = []
    for m in model.modules():
        if isinstance(m, CauchyActivation):
            vals.append(m.d.detach().abs().flatten())
    if not vals:
        return "n/a"
    d = torch.cat(vals)
    return f"mean={d.mean().item():.4f} median={d.median().item():.4f} max={d.max().item():.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="论文 4.1.4 / Table 6 复现：含噪动力系统")
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.05, 0.1],
                        help="噪声水平 σ（论文用 0 / 0.05 / 0.1）")
    parser.add_argument("--n-points", type=int, default=300, help="序列长度（论文 300）")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="训练集占比（论文 80%%）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-standardize", action="store_true",
                        help="关闭输入标准化（用于复现未标准化时 XNet 退化的现象）")
    parser.add_argument("--patience", type=int, default=0,
                        help="早停耐心（每 50 轮按验证 MSE 评估一次）。默认 0 即关闭，"
                             "以保持与论文 Table 6（未提早停）的可比性；设 >0 可做公平对比，见文件头")
    args = parser.parse_args()

    device = get_device(prefer_cuda=not args.cpu)
    print("=" * 84)
    print("论文 4.1.4 / Table 6 复现：含噪动力系统（训练带噪，测试无噪）")
    print(f"输入标准化: {'关闭' if args.no_standardize else '开启'}")
    print(f"device={device}  epochs={args.epochs}  lr={args.lr}  seed={args.seed}")
    print("=" * 84)

    rows = []
    for sigma in args.noise:
        X, Y_noisy, Y_clean = generate_series(args.n_points, sigma, seed=args.seed)
        n_tr = int(args.n_points * args.train_ratio)

        # 训练用带噪目标，测试用无噪目标 —— 论文的关键设计
        x_tr, y_tr = X[:n_tr], Y_noisy[:n_tr]
        x_te, y_te = X[n_tr:], Y_clean[n_tr:]

        # 该动力系统的状态取值在 [0.02, 1.81] 附近（均值约 1.24），
        # 而 XNet 的基函数中心默认铺在 [-1, 1]，不标准化则半数基函数落空，
        # 实测会让 XNet 反而输给 KAN。统计量只用训练段，避免未来信息泄漏。
        if not args.no_standardize:
            x_tr, x_te = standardize(x_tr, x_te)

        # 早停验证集从训练段末尾切出（时序不可随机划分），标签用带噪值 ——
        # 真实场景只能观测到含噪标签，用无噪 Y_clean 会泄漏测试端信息。
        x_val = y_val = None
        if args.patience > 0:
            n_fit = int(n_tr * 0.8)
            x_tr, y_tr, x_val, y_val = x_tr[:n_fit], y_tr[:n_fit], x_tr[n_fit:], y_tr[n_fit:]

        print(f"\n{'=' * 84}")
        print(f"噪声水平 σ = {sigma}   训练 {n_tr} 点（带噪） / 测试 {len(x_te)} 点（无噪）")
        print("=" * 84)

        # 论文配置：KAN [5,64,1] vs XNet [5,20,1]（XNet 参数更少）
        configs = [
            ("KAN [5,64,1]", lambda: SimpleKAN([5, 64, 1], num_grid=5, k=3)),
            ("XNet [5,20,1]", lambda: XNet(5, 20, 1)),
        ]

        per_sigma = {}
        for name, build in configs:
            set_seed(args.seed)
            model = build().to(device)
            res = train_regression(
                model, x_tr, y_tr,
                epochs=args.epochs, lr=args.lr,
                x_test=x_te, y_test=y_te, tag=f"σ={sigma} {name}",
                # 这里早停判据用验证 MSE 即可：σ=0.05 时噪声方差 2.5e-03 远小于
                # 目标方差（~0.4），MSE 未被噪声主导。exp5 的 snr=0.1 是相反情形，
                # 那里必须换成 RankIC，见 exp5 文件头。
                x_val=x_val, y_val=y_val, early_stop_patience=args.patience,
            )
            m = res["test"]
            per_sigma[name] = m["mse"]
            rows.append({
                "sigma": sigma, "model": name, "params": res["params"],
                "mse": m["mse"], "rmse": m["rmse"], "mae": m["mae"],
                "stop_ep": res.get("stopped_epoch", args.epochs), "time": res["time_s"],
            })
            extra = f"  d: {d_stats(model)}" if name.startswith("XNet") else ""
            print(f"  {name:<16s} params={res['params']:>6d}  test_MSE={m['mse']:.4e}"
                  f"  MAE={m['mae']:.4e}  time={res['time_s']:.1f}s{extra}")

        kan_mse = per_sigma.get("KAN [5,64,1]", float("nan"))
        xnet_mse = per_sigma.get("XNet [5,20,1]", float("nan"))
        if xnet_mse and math.isfinite(kan_mse / xnet_mse):
            print(f"  -> KAN/XNet MSE 比值: {kan_mse / xnet_mse:.1f}x")

    print("\n" + "=" * 84)
    print("本次复现汇总（测试集，无噪声真值）")
    print("=" * 84)
    print(format_table(rows, [
        ("sigma", "Noise σ"), ("model", "Model"), ("params", "Params"),
        ("mse", "MSE"), ("rmse", "RMSE"), ("mae", "MAE"),
        ("stop_ep", "StopEp"), ("time", "Time(s)"),
    ]))

    print("\n论文 Table 6 原始数值（供对照）")
    print("-" * 84)
    print("σ=0     KAN [5,64,1] MSE=1.3209e-05  |  XNet [5,20,1] MSE=4.7099e-07   (28.0x)")
    print("σ=0.05  KAN          MSE=1.6784e-03  |  XNet          MSE=4.5109e-04   ( 3.7x)")
    print("σ=0.1   KAN          MSE=9.4653e-03  |  XNet          MSE=6.5517e-04   (14.5x)")
    print("\n论文机理主张：σ 增大时 XNet 的 d_i 应整体变大（自动平滑噪声区）。")
    print("上方每个 σ 下打印的 d 统计量可用于检验这一点。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
