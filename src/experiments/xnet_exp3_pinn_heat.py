# experiments/xnet_exp3_pinn_heat.py
# coding=utf8
"""
论文 4.2 / Table 7 复现：Heat 方程的 PINN 求解（全新文件）。

论文: From Kolmogorov to Cauchy: Shallow XNet Surpasses KANs (NeurIPS 2025)

PDE（论文式 2）:
    u_t = ν * u_xx,  (x,t) ∈ [0,1] × [0,1]
    u(x,0) = sin(pi*x),  u(0,t) = u(1,t) = 0
解析解:
    u(x,t) = exp(-ν * pi^2 * t) * sin(pi*x)

损失（论文式 3）:
    loss = (1/no) * Σ |u_θ(z_i) - u(z_i)|^2  +  α * (1/ni) * Σ |u_t - ν*u_xx|^2
    ni = 2500 内部点, no = 150 边界点, α = 0.1

论文 Table 7:
    MLP  [2,20,20,1]  MSE=2.4536e-05  RMSE=4.9534e-03  MAE=3.8323e-03  43.8s
    XNet [2,20,1]     MSE=3.8936e-08  RMSE=1.9732e-04  MAE=1.5602e-04  43.5s
    KAN  [2,10,1]     MSE=1.5106e-07  RMSE=3.8866e-04  MAE=2.9661e-04  254.6s
    XNet [2,200,1]    MSE=3.6867e-09  RMSE=6.0718e-05  MAE=5.0027e-05  108.3s

注意论文式 (3) 的第一项按原文写作是"数据项"（用到解析解 u(z_i)），
而非纯边界/初值项。这里严格照论文实现：在边界与初值点上监督解析解，
内部点只施加 PDE 残差。这与标准 PINN 一致（边界/初值本就已知）。

MLP 基线用 tanh 而非 ReLU —— PINN 需要二阶可导，ReLU 的二阶导恒为 0，
会让 u_xx 项失效。论文未说明这点，但这是 PINN 领域的标准做法。

关于 ν 的取值（论文未给，本实现实测反推为 0.1）:
    ν 决定解的衰减速度，进而决定 MSE 的尺度 —— 这不是无关紧要的自由参数。
    ν=1.0 时 exp(-π²t) 在 t=1 已衰减到 5.2e-05，解在大半个域内近乎为零，
    网格 rms 仅 0.165；ν=0.1 时 rms 为 0.465。实测 20000 轮 / lr=1e-3：

        ν       XNet [2,20,1]   XNet [2,200,1]   论文对应值
        1.0     2.75e-06        6.83e-07         3.89e-08 / 3.69e-09  (差 70~185x)
        0.1     8.70e-08        1.29e-08         3.89e-08 / 3.69e-09  (差 2.2~3.5x)

    ν=0.1 才落到论文量级，故默认值改为 0.1。已排除其他解释：lr 扫描
    (1e-3/3e-3/1e-2) 显示 1e-3 已最优，非欠训练；mu_range 改成 (0,1) 对齐
    PDE 域反而更差（预激活落在 μ 区间内的比例从 96.4% 降到 55.0%）。

    因 MSE 随解尺度漂移，evaluate_grid 额外输出 rel_L2 = ||û-u||/||u||，
    跨 ν 比较应看这一列。

本实现的基线远强于论文基线，故 Table 7 的倍数关系不成立（ν=0.1，rel_L2）:
    MLP  [2,20,20,1]  5.10e-08（论文 2.45e-05，本实现好 480x）
    KAN  [2,10,1]     8.54e-10（论文 1.51e-07，本实现好 177x）
    此设置下 KAN 精度最高、XNet 次之，与论文"XNet 全面领先"的结论不一致。
    论文未公开 MLP/KAN 的训练细节，无法判断差异来自哪一侧，故不宣称复现
    Table 7 的排序。可复现的是 XNet 单层用 141 参数（KAN 的 47%）达到
    rel_L2 6.3e-04，以及同轮数下 XNet 耗时约为 KAN 的 1/3.6（81.4s vs 291.3s）。

运行:
    python -m experiments.xnet_exp3_pinn_heat
    python -m experiments.xnet_exp3_pinn_heat --epochs 20000 --nu 0.1
"""
import argparse
import math
import os
import sys
import time
from typing import Dict, Tuple

import torch
import torch.nn as nn

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.recall.models.xnet.xnet import XNet
from src.recall.models.xnet.xnet_baselines import MLP, SimpleKAN
from utils.xnet_experiment import format_table, get_device, regression_metrics, set_seed

def exact_solution(x: torch.Tensor, t: torch.Tensor, nu: float) -> torch.Tensor:
    """解析解 u(x,t) = exp(-ν*pi^2*t) * sin(pi*x)。"""
    return torch.exp(-nu * math.pi ** 2 * t) * torch.sin(math.pi * x)


def sample_points(ni: int, no: int, nu: float, device: torch.device):
    """
    采样内部点与边界/初值点（论文 4.2：ni=2500 内部点，no=150 边界点，均匀采样）。

    内部点用 sqrt(ni) x sqrt(ni) 的规则网格（"uniformly sampled"），
    边界点在三条边（t=0 初值、x=0 与 x=1 两侧）上均分。
    """
    side = int(math.sqrt(ni))
    gx = torch.linspace(0, 1, side + 2)[1:-1]          # 去掉边界，只留内部
    gt = torch.linspace(0, 1, side + 2)[1:-1]
    mx, mt = torch.meshgrid(gx, gt, indexing="ij")
    interior = torch.stack([mx.reshape(-1), mt.reshape(-1)], dim=-1).to(device)

    # 三段边界各分 no/3
    per = max(no // 3, 1)
    x0 = torch.linspace(0, 1, per)                      # t=0 初值边
    ic = torch.stack([x0, torch.zeros_like(x0)], dim=-1)
    tb = torch.linspace(0, 1, per)                      # x=0 与 x=1
    bc_l = torch.stack([torch.zeros_like(tb), tb], dim=-1)
    bc_r = torch.stack([torch.ones_like(tb), tb], dim=-1)
    boundary = torch.cat([ic, bc_l, bc_r], dim=0).to(device)

    bx = boundary[:, 0:1]
    bt = boundary[:, 1:2]
    b_val = exact_solution(bx, bt, nu)
    return interior, boundary, b_val


def pde_residual(model: nn.Module, pts: torch.Tensor, nu: float) -> torch.Tensor:
    """
    计算 Heat 方程残差 u_t - ν*u_xx。

    用 autograd 两次求导拿 u_xx。Cauchy 激活是有理函数，闭式无穷阶可导
    （论文附录 A.4），因此这里的二阶导数值稳定；这也正是论文主张
    XNet 适合 PDE 的原因之一。
    """
    pts = pts.clone().requires_grad_(True)
    u = model(pts)

    grad_u = torch.autograd.grad(u, pts, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_x = grad_u[:, 0:1]
    u_t = grad_u[:, 1:2]

    u_xx = torch.autograd.grad(u_x, pts, grad_outputs=torch.ones_like(u_x), create_graph=True)[0][:, 0:1]
    return u_t - nu * u_xx


def train_pinn(
    model: nn.Module,
    interior: torch.Tensor,
    boundary: torch.Tensor,
    b_val: torch.Tensor,
    nu: float,
    epochs: int,
    lr: float,
    alpha: float,
    tag: str = "",
    log_every: int = 0,
) -> Dict[str, object]:
    """论文式 (3) 的 PINN 训练：数据项 + α * PDE 残差项，Adam 优化。"""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    device = next(model.parameters()).device

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    model.train()
    for ep in range(epochs):
        optimizer.zero_grad(set_to_none=True)

        loss_data = torch.mean((model(boundary) - b_val) ** 2)
        loss_pde = torch.mean(pde_residual(model, interior, nu) ** 2)
        loss = loss_data + alpha * loss_pde

        loss.backward()
        optimizer.step()

        if not math.isfinite(loss.item()):
            print(f"  [{tag}] 第 {ep} 轮损失非有限，提前终止")
            break

        if log_every and (ep % log_every == 0 or ep == epochs - 1):
            print(f"  [{tag}] epoch {ep:>6d}  loss={loss.item():.4e}"
                  f"  (data={loss_data.item():.3e}, pde={loss_pde.item():.3e})")

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {"time_s": elapsed, "params": sum(p.numel() for p in model.parameters() if p.requires_grad)}


@torch.no_grad()
def evaluate_grid(model: nn.Module, nu: float, n: int, device: torch.device) -> Dict[str, float]:
    """
    在 n x n 的规则网格上与解析解比较（论文 Table 7 的评估方式）。

    额外返回 rel_l2 = ||u_pred - u|| / ||u||（相对 L2 误差）。
    论文只给 MSE/RMSE/MAE，但这些都随解的尺度漂移：ν 越大解衰减越快，
    t=1 时 u 已接近 0，MSE 会被尺度而非逼近质量支配（ν=1.0 时 rms 仅 0.165，
    ν=0.1 时为 0.465）。跨 ν 比较必须看 rel_l2。
    """
    gx = torch.linspace(0, 1, n)
    gt = torch.linspace(0, 1, n)
    mx, mt = torch.meshgrid(gx, gt, indexing="ij")
    pts = torch.stack([mx.reshape(-1), mt.reshape(-1)], dim=-1).to(device)
    truth = exact_solution(pts[:, 0:1], pts[:, 1:2], nu)
    model.eval()
    metrics = regression_metrics(model(pts), truth)

    truth_rms = float(truth.pow(2).mean().sqrt())
    metrics["rel_l2"] = metrics["rmse"] / truth_rms if truth_rms > 0 else float("nan")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="论文 4.2 / Table 7 复现：Heat 方程 PINN")
    parser.add_argument("--epochs", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--nu", type=float, default=0.1,
                        help="热扩散系数 ν。论文未给具体值，实测 0.1 才能对上 Table 7 量级，见文件头")
    parser.add_argument("--alpha", type=float, default=0.1, help="PDE 项权重（论文 α=0.1）")
    parser.add_argument("--ni", type=int, default=2500, help="内部点数（论文 2500）")
    parser.add_argument("--no", type=int, default=150, help="边界点数（论文 150）")
    parser.add_argument("--eval-grid", type=int, default=101)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--log-every", type=int, default=0)
    args = parser.parse_args()

    device = get_device(prefer_cuda=not args.cpu)
    print("=" * 78)
    print("论文 4.2 / Table 7 复现：Heat 方程 PINN 求解")
    print(f"u_t = {args.nu}*u_xx,  α={args.alpha},  ni={args.ni}, no={args.no}")
    print(f"device={device}  epochs={args.epochs}  lr={args.lr}  seed={args.seed}")
    print("=" * 78)

    interior, boundary, b_val = sample_points(args.ni, args.no, args.nu, device)
    print(f"实际采样: 内部点 {interior.shape[0]}，边界点 {boundary.shape[0]}")

    # 论文 Table 7 的四个配置。MLP 用 tanh（ReLU 二阶导为 0，PINN 不可用）
    configs = [
        ("MLP [2,20,20,1] tanh", lambda: MLP(2, [20, 20], 1, act="tanh")),
        ("XNet [2,20,1]", lambda: XNet(2, 20, 1)),
        ("KAN [2,10,1]", lambda: SimpleKAN([2, 10, 1], num_grid=5, k=3)),
        ("XNet [2,200,1]", lambda: XNet(2, 200, 1)),
    ]

    rows = []
    for name, build in configs:
        set_seed(args.seed)
        model = build().to(device)
        print(f"\n>>> {name}")
        info = train_pinn(
            model, interior, boundary, b_val, args.nu,
            args.epochs, args.lr, args.alpha, tag=name, log_every=args.log_every,
        )
        m = evaluate_grid(model, args.nu, args.eval_grid, device)
        rows.append({
            "model": name, "params": info["params"],
            "mse": m["mse"], "rmse": m["rmse"], "mae": m["mae"],
            "rel_l2": m["rel_l2"], "time": info["time_s"],
        })
        print(f"    MSE={m['mse']:.4e}  RMSE={m['rmse']:.4e}  MAE={m['mae']:.4e}"
              f"  rel_L2={m['rel_l2']:.3e}  time={info['time_s']:.1f}s")

    print("\n" + "=" * 78)
    print("本次复现结果（101x101 网格 vs 解析解）")
    print("=" * 78)
    print(format_table(rows, [
        ("model", "Model"), ("params", "Params"), ("mse", "MSE"),
        ("rmse", "RMSE"), ("mae", "MAE"), ("rel_l2", "rel_L2"), ("time", "Time(s)"),
    ]))

    print("\n论文 Table 7 原始数值（供对照）")
    print("-" * 78)
    print("MLP  [2,20,20,1]  MSE=2.4536e-05  RMSE=4.9534e-03  MAE=3.8323e-03  43.8s")
    print("XNet [2,20,1]     MSE=3.8936e-08  RMSE=1.9732e-04  MAE=1.5602e-04  43.5s")
    print("KAN  [2,10,1]     MSE=1.5106e-07  RMSE=3.8866e-04  MAE=2.9661e-04  254.6s")
    print("XNet [2,200,1]    MSE=3.6867e-09  RMSE=6.0718e-05  MAE=5.0027e-05  108.3s")
    print("\n注: 论文未给出 ν 与训练轮数，耗时也依赖硬件（论文用 i9-13900KF CPU + TensorFlow），")
    print("    因此绝对数值不可直接比较，重点看 XNet 与 KAN/MLP 的相对精度差距。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
