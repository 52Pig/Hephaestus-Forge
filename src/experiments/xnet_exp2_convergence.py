# experiments/xnet_exp2_convergence.py
# coding=utf8
"""
论文 Figure 1 / 定理 3.2 复现：收敛率 O(N^-r) 验证（全新文件）。

论文: From Kolmogorov to Cauchy: Shallow XNet Surpasses KANs (NeurIPS 2025)

这是全文的理论核心。论文 Table 2 的主张：

    架构        逼近率        达到误差 ε 所需神经元    阶数可调?
    ReLU MLP    O(N^-1/d)    O(ε^-d)                 ✗
    KAN         O(N^-k)      O(ε^-1/k)               ✗（受样条阶 k 限制）
    XNet        O(N^-r)      O(ε^-1/r)               ✓（任意 r > 0）

Figure 1 的做法：在 log-log 坐标下画"逼近误差 vs 神经元数 N"，
XNet 的斜率应显著陡于 ReLU 与 KAN。本脚本扫描宽度 N，对每个 N 训练到收敛，
再用最小二乘拟合 log(err) = -r * log(N) + c，报告实测的 r。

目标函数用实解析函数（定理 3.2 的前提），默认 f(x) = exp(sin(pi*x))。

复现边界（重要，本实验未能给出可信的收敛阶）:
    Adam 在约 1e-08 处触底，各架构在很小的 N 就撞上这个地板，之后误差不再
    随 N 下降，甚至非单调上升。此时最小二乘拟合出的"阶"反映的是优化器行为，
    而不是逼近阶。实测（20000 轮 / lr=1e-3，默认目标）:

        XNet  N=4  7.62e-06 → N=16 2.37e-07 → N=64 4.30e-08 → N=128 1.66e-08
        KAN   N=4  3.69e-08（最小宽度即触底）→ N=128 1.09e-08，全程贴地板
        拟合结果 XNet r=1.845 (R²=0.938)、ReLU r=1.954、KAN r=0.394 (R²=0.505)
        —— ReLU 的 r 反而超过 XNet，KAN 的 R² 仅 0.5，均违背 Table 2 的预期。

    已排除的解释:
    - **数值精度**：float64 复跑给出同样的 ~1e-08 地板（XNet N=64 为 4.15e-08，
      KAN N=64 为 3.83e-09），而 float32 表示 f 的量化 MSE 仅 7.7e-15。
      因此是优化地板，不是精度地板。
    - **目标太简单**：换成 exp(sin(4*pi*x)) 与 Runge 函数 1/(1+25x²) 后误差
      虽被抬高，但仍非单调（前者 N=16 为 2.66e-05、N=64 反升到 1.43e-04），
      拟合阶依旧不可信。

    要真正验证 O(N^-r)，需要 LBFGS 或二阶优化器把误差压到远低于 1e-08，
    并在更大的 N 区间上扫描。本脚本保留下来是为了复现 Table 2 的**定性排序**
    （XNet/KAN 的误差量级远优于 ReLU MLP），这一点是成立的。

    脚本会在拟合结果旁自动标注"触及优化地板"/"误差随 N 上升"，
    并同时给出 sup 范数的拟合阶 r_sup —— 定理 3.2 用的是 C0 范数而非 MSE。

运行:
    python -m experiments.xnet_exp2_convergence
    python -m experiments.xnet_exp2_convergence --widths 8 16 32 64 128 --epochs 5000
"""
import argparse
import math
import os
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.recall.models.xnet.xnet import XNet
from src.recall.models.xnet.xnet_baselines import MLP, SimpleKAN
from utils.xnet_experiment import format_table, get_device, set_seed, train_regression

def target_analytic(x: torch.Tensor) -> torch.Tensor:
    """实解析目标函数 f(x) = exp(sin(pi*x))，满足定理 3.2 的 f ∈ C^ω(K) 前提。"""
    return torch.exp(torch.sin(math.pi * x))


def fit_rate(widths: Sequence[int], errors: Sequence[float]) -> Tuple[float, float]:
    """
    最小二乘拟合 log(err) = -r * log(N) + c，返回 (r, 拟合 R^2)。

    r 即论文 Table 2 中的收敛阶。只用有限个 N 点拟合，因此 r 是经验估计，
    不是定理意义上的渐近阶。
    """
    valid = [(w, e) for w, e in zip(widths, errors) if e > 0 and math.isfinite(e)]
    if len(valid) < 2:
        return float("nan"), float("nan")

    logn = np.log(np.array([w for w, _ in valid], dtype=np.float64))
    loge = np.log(np.array([e for _, e in valid], dtype=np.float64))
    slope, intercept = np.polyfit(logn, loge, 1)

    pred = slope * logn + intercept
    ss_res = float(np.sum((loge - pred) ** 2))
    ss_tot = float(np.sum((loge - loge.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return -float(slope), r2


def main() -> int:
    parser = argparse.ArgumentParser(description="论文 Figure 1 / 定理 3.2 复现：收敛率验证")
    parser.add_argument("--widths", type=int, nargs="+", default=[4, 8, 16, 32, 64, 128],
                        help="扫描的隐层宽度 N")
    parser.add_argument("--epochs", type=int, default=8000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=2000)
    parser.add_argument("--n-test", type=int, default=2000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--plot", type=str, default="", help="给出路径则保存 log-log 收敛曲线图")
    args = parser.parse_args()

    device = get_device(prefer_cuda=not args.cpu)
    print("=" * 78)
    print("论文 Figure 1 / 定理 3.2 复现：逼近误差 vs 神经元数 N")
    print(f"目标函数 f(x)=exp(sin(pi*x))（实解析）  device={device}  epochs={args.epochs}")
    print("=" * 78)

    x_train = torch.linspace(-1, 1, args.n_train).unsqueeze(-1)
    y_train = target_analytic(x_train)
    step = 2.0 / max(args.n_test - 1, 1)
    x_test = torch.linspace(-1 + step / 2, 1 - step / 2, args.n_test).unsqueeze(-1)
    y_test = target_analytic(x_test)

    # 三个架构在相同宽度序列上扫描。KAN 的 dims=[1,N,1] 会让参数量远高于
    # 同宽度 XNet，这对 KAN 是有利的（更多参数），因此对比是保守的。
    families = {
        "XNet": lambda n: XNet(1, n, 1),
        "ReLU MLP": lambda n: MLP(1, [n], 1, act="relu"),
        "KAN (k=3,G=5)": lambda n: SimpleKAN([1, n, 1], num_grid=5, k=3),
    }

    curves: Dict[str, List[float]] = {k: [] for k in families}
    sup_curves: Dict[str, List[float]] = {k: [] for k in families}
    rows = []

    for fam_name, build in families.items():
        print(f"\n>>> {fam_name}")
        for n in args.widths:
            set_seed(args.seed)
            model = build(n).to(device)
            res = train_regression(
                model, x_train, y_train,
                epochs=args.epochs, lr=args.lr,
                x_test=x_test, y_test=y_test, tag=f"{fam_name} N={n}",
            )
            err = res["test"]["mse"]
            # 定理 3.2 用的是 C0（sup）范数，不是 MSE。两者的拟合阶相差约 2 倍，
            # 且 sup 范数对局部最差点更敏感，是与论文口径一致的指标。
            model.eval()
            with torch.no_grad():
                sup_err = float((model(x_test.to(device)) - y_test.to(device)).abs().max())

            curves[fam_name].append(err)
            sup_curves[fam_name].append(sup_err)
            rows.append({
                "family": fam_name, "N": n, "params": res["params"],
                "mse": err, "sup": sup_err, "time": res["time_s"],
            })
            print(f"    N={n:>4d}  params={res['params']:>7d}  test_MSE={err:.4e}"
                  f"  supL={sup_err:.4e}  time={res['time_s']:.1f}s")

    print("\n" + "=" * 78)
    print("全部结果")
    print("=" * 78)
    print(format_table(rows, [
        ("family", "Family"), ("N", "Width N"), ("params", "Params"),
        ("mse", "Test MSE"), ("sup", "sup|err|"), ("time", "Time(s)"),
    ]))

    print("\n" + "=" * 78)
    print("拟合收敛阶 r（log(MSE) = -r*log(N) + c）")
    print("=" * 78)
    OPT_FLOOR = 1e-08   # 实测的 Adam 优化地板，见文件头说明
    rate_rows = []
    for fam_name, errs in curves.items():
        r, r2 = fit_rate(args.widths, errs)
        r_sup, r2_sup = fit_rate(args.widths, sup_curves[fam_name])

        # 判定拟合是否可信：触底或非单调都会让"阶"失去意义
        n_floor = sum(1 for e in errs if e < 10 * OPT_FLOOR)
        non_mono = sum(1 for a, b in zip(errs, errs[1:]) if b > a)
        flags = []
        if n_floor >= 2:
            flags.append(f"{n_floor}/{len(errs)} 个点触及优化地板")
        if non_mono:
            flags.append(f"{non_mono} 处误差随 N 上升")

        rate_rows.append({"family": fam_name, "r": r, "r2": r2,
                          "r_sup": r_sup, "r2_sup": r2_sup})
        print(f"  {fam_name:<16s} r_MSE={r:>7.3f} (R^2={r2:.4f})   "
              f"r_sup={r_sup:>7.3f} (R^2={r2_sup:.4f})")
        if flags:
            print(f"    {'':16s} [!] {'；'.join(flags)} —— 该拟合阶不可信")

    print("\n论文 Table 2 的理论预期:")
    print("  XNet     O(N^-r)，r 可任意大 —— 实测 r 应显著大于其他两者")
    print("  ReLU MLP O(N^-1/d)，d=1 时 r≈1")
    print("  KAN      O(N^-k)，受样条阶 k 限制")
    print("\n注: 定理 3.2 是 C0（sup）范数意义下的率，故 r_sup 才是与论文同口径的列；")
    print("    r_MSE 因误差平方约为其 2 倍。关键看三者斜率的相对大小，而非绝对值。")
    print("\n重要：本实验未能给出可信的收敛阶，原因见文件头 —— Adam 在约 1e-08 处")
    print("      触底（已用 float64 排除数值精度），各架构在小 N 即触底，")
    print("      拟合出的\"阶\"实际反映优化器行为而非逼近阶。仅 Table 2 的定性")
    print("      排序（XNet/KAN 远优于 ReLU）可复现。")

    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plt.figure(figsize=(7, 5))
            for fam_name, errs in curves.items():
                plt.loglog(args.widths, errs, marker="o", label=fam_name)
            plt.xlabel("Number of neurons N")
            plt.ylabel("Test MSE")
            plt.title("Approximation error vs width (cf. paper Figure 1)")
            plt.grid(True, which="both", alpha=0.3)
            plt.legend()
            os.makedirs(os.path.dirname(os.path.abspath(args.plot)), exist_ok=True)
            plt.savefig(args.plot, dpi=150, bbox_inches="tight")
            print(f"\n收敛曲线已保存: {args.plot}")
        except ImportError:
            print("\n未安装 matplotlib，跳过绘图")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
