# experiments/xnet_exp1_heaviside.py
# coding=utf8
"""
论文 4.1.1 / Table 3 复现：Heaviside 阶跃函数逼近（全新文件）。

论文: From Kolmogorov to Cauchy: Shallow XNet Surpasses KANs (NeurIPS 2025)

目标函数（论文式 1）:
    f(x) = 1, x > 0
           0, x <= 0

论文 Table 3 报告的结果:
    Model            Architecture       MSE        RMSE       MAE
    XNet             [1,64,1]           8.99e-08   3.00e-04   1.91e-04
    ReLU (shallow)   [1,64,1]           2.05e-03   4.53e-02   8.82e-03
    ReLU (deep)      [1,64,64,1]        6.81e-05   8.25e-03   3.76e-04
    KAN              [1,1] (200 grids)  5.98e-04   2.45e-02   3.03e-03

论文结论: XNet 的 MSE 比 KAN 低约 1000 倍，且在不连续点附近过渡平滑，
不出现 B-spline / KAN 的 "overshoot" 振荡（论文 Figure 4）。

这是全文最关键的实验 —— 定理 3.2 只覆盖实解析函数，而 Heaviside 不连续，
论文 Remark 3.3 用有理逼近对 |x|^α 的近指数收敛经典结果来解释这一现象。

本实现实测（默认 20000 轮 / lr=1e-3）:
    XNet [1,64,1]        4.78e-08   （论文 8.99e-08，同量级）
    ReLU shallow         1.11e-03   （论文 2.05e-03，同量级）
    ReLU deep [64,64]    4.42e-08   （论文 6.81e-05，本实现好 1500x）
    KAN [1,1] G=200      5.99e-04   （论文 5.98e-04，近乎一致）

    需要修正论文的一处对照："单层 XNet 胜过深层 ReLU"在充分训练下不成立 ——
    深层 ReLU 在 20000 轮收敛到 4.42e-08，与 XNet 打平。8000 轮时 XNet
    5.83e-05 优于深层 ReLU 2.76e-04，若只训练到这里就会误判为"精度领先"。
    可复现的结论是参数效率：XNet 用 385 参数达到深层 ReLU 4353 参数的精度
    （11x），以及对浅层 ReLU / KAN 领先 4~5 个数量级。

运行:
    python -m experiments.xnet_exp1_heaviside
    python -m experiments.xnet_exp1_heaviside --epochs 20000 --seed 0
"""
import argparse
import os
import sys

import torch

# 允许直接以脚本方式运行（python experiments/xnet_exp1_heaviside.py）
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.recall.models.xnet.xnet import XNet
from src.recall.models.xnet.xnet_baselines import MLP, SimpleKAN
from utils.xnet_experiment import format_table, get_device, set_seed, train_regression

def heaviside(x: torch.Tensor) -> torch.Tensor:
    """论文式 (1)：f(x) = 1 if x > 0 else 0。"""
    return (x > 0).to(x.dtype)


def make_data(n_train: int = 1000, n_test: int = 1000, lo: float = -1.0, hi: float = 1.0):
    """
    在 [-1, 1] 上采样。训练点用均匀网格（论文未指定采样方式，
    均匀网格对不连续点的覆盖最稳定），测试点做半格偏移，
    避免与训练点重合而高估精度。
    """
    x_train = torch.linspace(lo, hi, n_train).unsqueeze(-1)
    step = (hi - lo) / max(n_test - 1, 1)
    x_test = torch.linspace(lo + step / 2, hi - step / 2, n_test).unsqueeze(-1)
    return x_train, heaviside(x_train), x_test, heaviside(x_test)


def main() -> int:
    parser = argparse.ArgumentParser(description="论文 Table 3 复现：Heaviside 阶跃函数逼近")
    parser.add_argument("--epochs", type=int, default=20000, help="训练轮数（全批 Adam）")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam 学习率（论文 B.7 用 1e-3）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--cpu", action="store_true", help="强制用 CPU（论文附录 B.1 用 CPU）")
    parser.add_argument("--log-every", type=int, default=0, help=">0 时打印训练过程")
    args = parser.parse_args()

    device = get_device(prefer_cuda=not args.cpu)
    print("=" * 78)
    print("论文 4.1.1 / Table 3 复现：Heaviside 阶跃函数逼近")
    print(f"device={device}  epochs={args.epochs}  lr={args.lr}  seed={args.seed}")
    print("=" * 78)

    x_train, y_train, x_test, y_test = make_data(args.n_train, args.n_test)

    # 论文 Table 3 的四个配置。KAN 用 [1,1] + 200 grids（论文原文设置）
    configs = [
        ("XNet [1,64,1]", lambda: XNet(1, 64, 1)),
        ("ReLU shallow [1,64,1]", lambda: MLP(1, [64], 1, act="relu")),
        ("ReLU deep [1,64,64,1]", lambda: MLP(1, [64, 64], 1, act="relu")),
        ("KAN [1,1] G=200 k=3", lambda: SimpleKAN([1, 1], num_grid=200, k=3)),
    ]

    rows = []
    for name, build in configs:
        set_seed(args.seed)  # 每个模型用同一种子，保证初始化条件可比
        model = build().to(device)
        print(f"\n>>> {name}  (params={sum(p.numel() for p in model.parameters())})")
        res = train_regression(
            model,
            x_train,
            y_train,
            epochs=args.epochs,
            lr=args.lr,
            x_test=x_test,
            y_test=y_test,
            log_every=args.log_every,
            tag=name,
        )
        m = res["test"]
        rows.append(
            {
                "model": name,
                "params": res["params"],
                "mse": m["mse"],
                "rmse": m["rmse"],
                "mae": m["mae"],
                "time": res["time_s"],
            }
        )
        print(f"    test MSE={m['mse']:.4e}  RMSE={m['rmse']:.4e}  MAE={m['mae']:.4e}"
              f"  time={res['time_s']:.1f}s")

    print("\n" + "=" * 78)
    print("本次复现结果（测试集）")
    print("=" * 78)
    print(
        format_table(
            rows,
            [
                ("model", "Model"),
                ("params", "Params"),
                ("mse", "MSE"),
                ("rmse", "RMSE"),
                ("mae", "MAE"),
                ("time", "Time(s)"),
            ],
        )
    )

    print("\n论文 Table 3 原始数值（供对照）")
    print("-" * 78)
    print("XNet           [1,64,1]           MSE=8.99e-08  RMSE=3.00e-04  MAE=1.91e-04")
    print("ReLU (shallow) [1,64,1]           MSE=2.05e-03  RMSE=4.53e-02  MAE=8.82e-03")
    print("ReLU (deep)    [1,64,64,1]        MSE=6.81e-05  RMSE=8.25e-03  MAE=3.76e-04")
    print("KAN            [1,1] (200 grids)  MSE=5.98e-04  RMSE=2.45e-02  MAE=3.03e-03")

    xnet_mse = rows[0]["mse"]
    kan_mse = rows[-1]["mse"]
    if xnet_mse > 0:
        print(f"\n本次 XNet / KAN 的 MSE 比值: {kan_mse / xnet_mse:.1f}x（论文约 1000x）")
    print("\n注: KAN 基线为精简复现（无自适应网格 / LBFGS），数值不完全等同论文，")
    print("    详见 docs/experiments/XNET_RESEARCH.md 的“复现边界”一节。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
