# models/xnet.py
# coding=utf8
"""
Shallow XNet —— 论文主体架构（全新文件，不修改任何已有代码）。

论文: From Kolmogorov to Cauchy: Shallow XNet Surpasses KANs (NeurIPS 2025)

论文附录 A.5 定义的函数类（单隐层，无深度）：

    X_M := { x -> sum_{i=1..M} a_i * φ(w_i^T x + b_i) }

定理 3.2: 对任意紧集 K ⊂ R^d 上的实解析函数 f ∈ C^ω(K)，存在 g_M ∈ X_M 使
    ||f - g_M||_{C0(K)} = O(M^{-k})  对任意 k > 0 成立。
即达到误差 ε 所需神经元数 N = O(ε^{-1/r})，r 可任意大（论文 Table 2）。
对比: ReLU MLP 为 O(N^{-1/d})（维数灾难），KAN 为 O(N^{-k})（k 为样条阶数，固定）。

实现要点（论文未给出的工程决策，见 docs/experiments/XNET_RESEARCH.md "实现决策"）：
- Linear 层不带 bias，平移自由度由 CauchyActivation 的可训练 μ 承担。
  若两者同时保留则 b_i 与 μ_i 是同一个自由度，属冗余参数化，会拖慢收敛。
- 输入建议先标准化到 ~[-1, 1]，与 μ ~ U(-1, 1) 的初始铺设区间对齐。
"""
import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .cauchy import CauchyActivation

class XNet(nn.Module):
    """
    单隐层 XNet（论文主架构，形如 [in_dim, width, out_dim]）。

    forward: x -> Linear(no bias) -> CauchyActivation -> Linear -> y

    论文中的配置示例：
    - Heaviside 阶跃函数:  [1, 64, 1]
    - 特殊函数基准:        [2, 500, 1] / [2, 5000, 1]
    - Heat / Poisson PINN: [2, 20, 1] / [2, 200, 1]
    - 含噪动力系统:        [5, 20, 1]
    - PPO actor/critic:    64 个基函数

    Args:
        in_dim:  输入维度 d
        width:   Cauchy 基函数个数 N（论文中的 M）
        out_dim: 输出维度
        init_d:  Cauchy 感受野初始尺度，None 则用 1/sqrt(width)
        out_bias: 输出层是否带 bias（拟合非零均值目标时建议 True）
        mu_range: 基函数中心 μ 的初始铺设区间。默认 (-1, 1) 对应标准化输入；
                  输入未标准化时应传入实际数据范围，否则大量基函数落在
                  无数据区域（见 docs/experiments/XNET_RESEARCH.md 实现决策第 5 条）
    """

    def __init__(
        self,
        in_dim: int,
        width: int,
        out_dim: int = 1,
        init_d: Optional[float] = None,
        out_bias: bool = True,
        mu_range: Tuple[float, float] = (-1.0, 1.0),
    ):
        super().__init__()
        self.in_dim = in_dim
        self.width = width
        self.out_dim = out_dim

        # 不带 bias：平移自由度交给 CauchyActivation 的可训练 μ，避免冗余参数化
        self.proj = nn.Linear(in_dim, width, bias=False)
        self.act = CauchyActivation(width, init_d=init_d, mu_range=mu_range)
        self.out = nn.Linear(width, out_dim, bias=out_bias)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # 预激活 z = w^T x 的标准差需与 μ 的铺设区间同量级，否则数据落在
        # 基函数之外。x 标准化后 Var(z) = in_dim * Var(w)，故取 std = 1/sqrt(in_dim)
        # 使 std(z) ≈ 1，与 mu_range=(-1,1) 对齐。
        #
        # 实测（标准化输入下"预激活落在 [-1,1] 内的占比"）：
        #   std=1.0 时  in_dim=1 → 79.4%，in_dim=5 → 38.1%，in_dim=10 → 27.7%
        # 高维下大量基函数落空，是 exp3/exp4 一度输给 KAN 的根因。
        nn.init.normal_(self.proj.weight, mean=0.0, std=1.0 / math.sqrt(max(self.in_dim, 1)))
        self.act.reset_parameters()
        # 输出层小初始化：让初始输出接近 0，避免大残差主导早期梯度
        nn.init.normal_(self.out.weight, mean=0.0, std=0.1)
        if self.out.bias is not None:
            nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., in_dim] -> [..., out_dim]"""
        return self.out(self.act(self.proj(x)))

    def basis(self, x: torch.Tensor) -> torch.Tensor:
        """
        返回隐层的 Cauchy 基函数响应 [..., width]，用于可视化基函数
        局部化程度、或把 XNet 当作特征提取器接入下游模型。
        """
        return self.act(self.proj(x))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extra_repr(self) -> str:
        return f"[{self.in_dim}, {self.width}, {self.out_dim}]"


class DeepXNet(nn.Module):
    """
    多隐层 XNet 变体（论文主张单层足够，此类仅用于消融对比）。

    论文引用的 [16] 表明 Cauchy 激活在深层结构（MLP/CNN/ResNet）中同样可用，
    但本文的理论结果只覆盖单层。跑消融实验时用它验证"加深是否真的无收益"。
    """

    def __init__(
        self,
        in_dim: int,
        widths: Sequence[int],
        out_dim: int = 1,
        init_d: Optional[float] = None,
    ):
        super().__init__()
        assert len(widths) >= 1, "widths 至少要有一层"

        layers = []
        prev = in_dim
        for w in widths:
            layers.append(nn.Linear(prev, w, bias=False))
            layers.append(CauchyActivation(w, init_d=init_d))
            prev = w
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(prev, out_dim, bias=True)

        # 同 XNet：按扇入缩放，使各层预激活标准差与 μ 铺设区间同量级
        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.out:
                nn.init.normal_(m.weight, mean=0.0, std=1.0 / math.sqrt(max(m.in_features, 1)))
        nn.init.normal_(self.out.weight, mean=0.0, std=0.1)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.body(x))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
