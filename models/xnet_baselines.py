# models/xnet_baselines.py
# coding=utf8
"""
论文对比用基线模型（全新文件，不修改任何已有代码）。

论文: From Kolmogorov to Cauchy: Shallow XNet Surpasses KANs (NeurIPS 2025)

包含两类基线：
1. MLP        —— 论文中的 ReLU MLP（浅层 [1,64,1] 与深层 [1,64,64,1]）；
2. SimpleKAN  —— B-spline 边激活的 Kolmogorov-Arnold Network。

关于 SimpleKAN 的重要说明（诚实的实现边界）：
本文件实现的是 KAN 的标准形式（论文 3.1 节公式）：

    φ(x) = w_b * b(x) + w_s * sum_i c_i * B_i(x),   b(x) = silu(x)

它是 pykan 官方实现的一个**精简复现**，不含官方版的网格自适应更新
(update_grid_from_samples)、剪枝、符号回归等特性。因此本文件的 KAN 数值
不能直接等同于论文表格里的 KAN 数值 —— 论文用的是原作者的 pykan，并采用
LBFGS + 渐进加密网格 (G = 3,5,10,20,50)。若要严格复现 KAN 侧的数字，
应装 pykan 后用 scripts/ 里的 --kan-impl pykan 选项（若可用）。

这一点在 docs/experiments/XNET_RESEARCH.md 的"复现边界"一节同样有记录，避免误读实验结论。
"""
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.components import MLP as _SharedMLP

class MLP(_SharedMLP):
    """Paper baseline API backed by the project's reusable MLP component."""

    def __init__(
        self,
        in_dim: int,
        widths: Sequence[int],
        out_dim: int = 1,
        act: str = "relu",
    ):
        super().__init__(in_dim=in_dim, widths=widths, out_dim=out_dim, act=act)


def b_spline_basis(x: torch.Tensor, grid: torch.Tensor, k: int) -> torch.Tensor:
    """
    Cox-de Boor 递推计算 B-spline 基函数。

    Args:
        x:    [batch, in_dim] 输入
        grid: [in_dim, num_knots] 节点向量（含两端各 k 个延拓节点）
        k:    样条阶数（论文常用 k=3）

    Returns:
        [batch, in_dim, num_basis] 其中 num_basis = num_knots - k - 1
    """
    x = x.unsqueeze(-1)                      # [batch, in_dim, 1]
    g = grid.unsqueeze(0)                    # [1, in_dim, num_knots]

    # k=0：区间指示函数
    bases = ((x >= g[..., :-1]) & (x < g[..., 1:])).to(x.dtype)

    # 逐阶递推抬升
    for p in range(1, k + 1):
        left_num = x - g[..., : -(p + 1)]
        left_den = g[..., p:-1] - g[..., : -(p + 1)]
        right_num = g[..., p + 1 :] - x
        right_den = g[..., p + 1 :] - g[..., 1:-p]

        # 节点重合时分母为 0，按 B-spline 惯例该项取 0
        left = left_num / left_den.clamp(min=1e-8) * bases[..., :-1]
        right = right_num / right_den.clamp(min=1e-8) * bases[..., 1:]
        bases = left + right

    return bases


class KANLayer(nn.Module):
    """
    单层 KAN（B-spline 边激活），论文 3.1 节公式：

        φ(x) = w_b * b(x) + w_s * sum_i c_i * B_i(x),  b(x) = silu(x)

    每条"边"(in_dim -> out_dim) 各持有一组样条系数，因此参数量为
    in_dim * out_dim * (num_basis + 2)，明显高于同宽度的 XNet。

    grid 在 __init__ 时固定（[-1, 1] 均匀划分并做 k 阶延拓），
    不实现官方 pykan 的自适应网格更新 —— 见本文件顶部说明。
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_grid: int = 5,
        k: int = 3,
        grid_range: tuple = (-1.0, 1.0),
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_grid = num_grid
        self.k = k

        # 均匀网格 + 两端各 k 个延拓节点
        h = (grid_range[1] - grid_range[0]) / num_grid
        knots = torch.arange(-k, num_grid + k + 1, dtype=torch.float32) * h + grid_range[0]
        grid = knots.unsqueeze(0).repeat(in_dim, 1)          # [in_dim, num_knots]
        self.register_buffer("grid", grid)

        self.num_basis = grid.shape[1] - k - 1
        self.coef = nn.Parameter(torch.empty(in_dim, out_dim, self.num_basis))
        self.w_base = nn.Parameter(torch.empty(in_dim, out_dim))
        self.w_spline = nn.Parameter(torch.empty(in_dim, out_dim))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            # 系数小随机初始化，等价于官方实现的 noise_scale 默认量级
            nn.init.normal_(self.coef, mean=0.0, std=0.1)
            # Xavier 式尺度，避免宽层输出方差过大
            bound = 1.0 / max(self.in_dim, 1) ** 0.5
            self.w_base.uniform_(-bound, bound)
            self.w_spline.fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, in_dim] -> [batch, out_dim]"""
        base = F.silu(x)                                       # [batch, in_dim]
        bases = b_spline_basis(x, self.grid, self.k)           # [batch, in_dim, num_basis]

        # 样条分支：对每条边做 sum_i c_i * B_i(x)，再在 in_dim 上求和
        spline = torch.einsum("bin,ion->bio", bases, self.coef)  # [batch, in_dim, out_dim]
        spline = (spline * self.w_spline.unsqueeze(0)).sum(dim=1)

        base_out = (base.unsqueeze(-1) * self.w_base.unsqueeze(0)).sum(dim=1)
        return base_out + spline


class SimpleKAN(nn.Module):
    """
    多层 KAN，由 KANLayer 堆叠而成。

    论文中的配置：[1,1] (200 grids)、[1,3,1]、[2,10,1]、[4,2,2,1]、
    [100,1,1]、[5,64,1] 等。dims 直接按论文记法传入，如 [2, 10, 1]。
    """

    def __init__(
        self,
        dims: Sequence[int],
        num_grid: int = 5,
        k: int = 3,
        grid_range: tuple = (-1.0, 1.0),
    ):
        super().__init__()
        assert len(dims) >= 2, "dims 至少要含输入与输出维度，如 [2, 10, 1]"
        self.layers = nn.ModuleList(
            [
                KANLayer(dims[i], dims[i + 1], num_grid=num_grid, k=k, grid_range=grid_range)
                for i in range(len(dims) - 1)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
