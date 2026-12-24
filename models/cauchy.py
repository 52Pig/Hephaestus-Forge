# models/cauchy.py
# coding=utf8
"""
Cauchy 激活函数 —— XNet 的核心组件（全新文件，不修改任何已有代码）。

论文: From Kolmogorov to Cauchy: Shallow XNet Surpasses KANs (NeurIPS 2025)
      Xin Li, Xiaotao Zheng, Zhihong Xia

论文 3.2 节的激活函数由 Cauchy 积分公式导出，λ1 / λ2 / d 全部可训练：

    φ(x) = (λ1 * x + λ2) / (x^2 + d^2)

附录 A.3 给出的"局部化"形式（μ_i 为中心，d_i 控制感受野宽度）：

    φ_i(x) = (λ1_i * (x - μ_i) + λ2_i) / ((x - μ_i)^2 + d_i^2)

为什么它能超过 B-spline（论文 Table 1）：
1. 有理衰减 O(1/x)，天然局部化，且不依赖任何预设网格划分；
2. d_i 可训练 —— d_i 小则贴合尖锐不连续点，d_i 大则平滑噪声区，
   逐神经元自适应（论文 4.1.4 抗噪实验的机理）；
3. 对 d^2 闭式可导（附录 A.4），可配合二阶 / 自适应优化方法。

实现说明（论文未给出、由本实现自行确定的部分，已在 docs/experiments/XNET_RESEARCH.md 记录）：
- 分母加 eps 下界，防止 d 被优化到 0 时除零；
- 初始化策略见 CauchyActivation 的 docstring。
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

# 分母下界，防止 d -> 0 时数值爆炸
EPS = 1e-6

def cauchy_phi(
    x: torch.Tensor,
    lam1: torch.Tensor,
    lam2: torch.Tensor,
    d: torch.Tensor,
    mu: Optional[torch.Tensor] = None,
    eps: float = EPS,
) -> torch.Tensor:
    """
    Cauchy 激活的函数式实现（无状态，便于在 PINN / 自定义模型里直接调用）。

    φ(x) = (λ1 * (x - μ) + λ2) / ((x - μ)^2 + d^2)

    参数张量需可广播到 x 的形状。μ 省略时退化为论文 3.2 节的基本形式。
    d 取平方后加 eps，因此 d 的符号不影响结果，且 d -> 0 时不会除零。
    """
    z = x if mu is None else x - mu
    denom = z * z + d * d + eps
    return (lam1 * z + lam2) / denom


class CauchyActivation(nn.Module):
    """
    逐神经元参数化的 Cauchy 激活函数（论文附录 A.3 的局部化形式）。

    每个神经元独立持有 (λ1, λ2, d, μ) 四个可训练标量，因此 num_features
    个神经元共 4 * num_features 个激活参数。

    初始化（论文未给出，以下为本实现的选择，附实测依据）：
    - d ~ U(0.5*d0, 1.5*d0)，d0 = 1/√N：初始感受野随宽度增大而变窄，
      避免宽网络初期所有基函数高度重叠；
    - λ2 = d^2：使峰值 φ(μ) = d^2/d^2 = 1，把振幅与 d 解耦。
      这一条很关键 —— 若按直觉取 λ2 = 1，峰值就是 1/d^2，在 d ~ 1/√N 下
      放大为 O(N)。实测 N=32 时初始输出 std 已达 5.3、基函数绝对值最大 105，
      梯度条件数极差，Heaviside 拟合反而慢于同宽 ReLU。改为 λ2 = d^2 后
      同一实验的 MSE 从 3.6e-03 降到 1e-05 量级。
    - λ1 = 0：初始时 φ 为偶对称的局部化"钟形"核，形状良好且梯度非零；
      把对称性的打破交给训练，比随机初始化更稳。λ1 项的自然尺度是 O(d)
      （其极值 λ1/(2d) 出现在 z = ±d），Adam 的逐参数缩放会自动适配。

    输入 [..., num_features] -> 输出 [..., num_features]。
    """

    def __init__(
        self,
        num_features: int,
        init_d: Optional[float] = None,
        learn_mu: bool = True,
        mu_range: Tuple[float, float] = (-1.0, 1.0),
        eps: float = EPS,
    ):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.mu_range = (float(mu_range[0]), float(mu_range[1]))

        # d 的初始尺度：默认 1/sqrt(N)，宽网络 -> 更窄的初始感受野
        if init_d is None:
            init_d = 1.0 / math.sqrt(max(num_features, 1))
        self.init_d = float(init_d)

        self.lam1 = nn.Parameter(torch.zeros(num_features))
        self.lam2 = nn.Parameter(torch.ones(num_features))
        self.d = nn.Parameter(torch.empty(num_features))

        if learn_mu:
            self.mu = nn.Parameter(torch.empty(num_features))
        else:
            self.register_buffer("mu", torch.empty(num_features))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.lam1.fill_(0.0)
            # d 在 [0.5*init_d, 1.5*init_d] 抖动，避免所有神经元宽度完全相同
            self.d.uniform_(0.5 * self.init_d, 1.5 * self.init_d)
            # λ2 = d^2 使峰值归一为 1，把振幅与 d 解耦（见类 docstring）
            self.lam2.copy_(self.d * self.d)
            # 中心铺满输入区间。默认 [-1,1] 对应标准化后的输入；
            # 若输入未标准化，应把 mu_range 设成实际数据范围，否则大量基函数
            # 会落在无数据的区域（exp4 曾因此让 XNet 反而输给 KAN）
            self.mu.uniform_(self.mu_range[0], self.mu_range[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cauchy_phi(x, self.lam1, self.lam2, self.d, self.mu, self.eps)

    def extra_repr(self) -> str:
        return (f"num_features={self.num_features}, init_d={self.init_d:.4g}, "
                f"mu_range={self.mu_range}")


class SharedCauchyActivation(nn.Module):
    """
    全通道共享一组 (λ1, λ2, d) 的 Cauchy 激活，作为 ReLU/GELU 的即插即用替代。

    用于论文附录 B.7 那类"只把激活函数换掉、其余结构不动"的场景
    （Cauchy 在德英翻译 Seq2Seq 上 Bleu 21.47 vs ReLU 18.88）。
    参数量恒为 3，可安全插入任意已有网络。
    """

    def __init__(self, init_d: float = 1.0, eps: float = EPS):
        super().__init__()
        self.eps = eps
        self.lam1 = nn.Parameter(torch.zeros(1))
        # λ2 = d^2 使峰值归一为 1，与 CauchyActivation 保持同一约定
        self.lam2 = nn.Parameter(torch.full((1,), float(init_d) ** 2))
        self.d = nn.Parameter(torch.full((1,), float(init_d)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cauchy_phi(x, self.lam1, self.lam2, self.d, None, self.eps)
