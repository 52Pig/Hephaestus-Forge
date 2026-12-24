"""Reusable listwise and pairwise ranking objectives."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ListwiseRankingLoss(nn.Module):
    """
    Listwise排序损失 - ListNet实现
    基于概率分布的交叉熵，优化整个列表的排序
    """

    def __init__(self, temperature: float = 1.0, eps: float = 1e-10):
            super().__init__()
            self.temperature = temperature  # 温度参数，控制分布的平滑程度
            self.eps = eps

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor,
                    mask: Optional[torch.Tensor] = None) -> torch.Tensor:
            """
            Args:
                predictions: [batch_size] 预测分数
                targets: [batch_size] 真实目标值（用于确定排序）
                mask: [batch_size] 可选的掩码，用于过滤无效样本

            Returns:
                listwise损失
            """
            # 处理NaN和Inf
            predictions = torch.nan_to_num(predictions, nan=0.0, posinf=10.0, neginf=-10.0)
            targets = torch.nan_to_num(targets, nan=0.0, posinf=10.0, neginf=-10.0)

            # 应用掩码
            if mask is not None:
                predictions = predictions[mask]
                targets = targets[mask]

            if predictions.numel() == 0:
                return torch.tensor(0.0, device=predictions.device, requires_grad=True)

            # 温度缩放
            predictions = predictions / self.temperature

            # 创建基于目标的概率分布（理想分布）
            # 使用softmax将目标转换为概率分布
            target_probs = F.softmax(targets, dim=0)

            # 预测分布
            pred_probs = F.softmax(predictions, dim=0)

            # 添加eps避免log(0)
            pred_probs = torch.clamp(pred_probs, min=self.eps)

            # 交叉熵损失: -sum(target_probs * log(pred_probs))
            loss = -torch.sum(target_probs * torch.log(pred_probs))

            return loss

class ApproxNDCGLoss(nn.Module):
    """
    可微的 ApproxNDCG 损失（Approximate NDCG Loss）
    参考：A General Approximation Framework for Direct Optimization of IR Measures
    """
    def __init__(self, temperature: float = 0.5, k: Optional[int] = None, eps: float = 1e-10):
        super().__init__()
        self.temperature = temperature   # 越小越接近硬排序，但梯度越稀疏
        self.k = k                       # 可选，只关注前 k 个结果
        self.eps = eps

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            predictions: [n] 预测分数（越大代表模型认为越好）
            targets:     [n] 相关性标签（真实收益，越大越好）
            mask:        [n] 布尔掩码，True 表示有效样本
        Returns:
            标量损失 = 1 - ApproxNDCG
        """
        predictions = torch.nan_to_num(predictions, nan=0.0, posinf=10.0, neginf=-10.0)
        targets = torch.nan_to_num(targets, nan=0.0, posinf=10.0, neginf=-10.0)

        if mask is not None:
            predictions = predictions[mask]
            targets = targets[mask]

        n = predictions.shape[0]
        if n < 2:
            return torch.tensor(0.0, device=predictions.device, requires_grad=True)

        k = min(self.k or n, n)

        # 1. 计算理想 DCG（用于归一化）
        ideal_relevance, _ = torch.sort(targets, descending=True)
        positions = torch.arange(1, n + 1, device=predictions.device, dtype=torch.float32)
        discounts = 1.0 / torch.log2(positions + 1.0)          # 标准 DCG 折扣
        ideal_gains = torch.pow(2.0, ideal_relevance) - 1.0     # 指数增益，也可直接用 gains = targets
        ideal_dcg = torch.sum(ideal_gains * discounts)

        if ideal_dcg < self.eps:
            return torch.tensor(0.0, device=predictions.device, requires_grad=True)

        # 2. 计算平滑的预测排序位置（ApproxNDCG 核心）
        #    p_ij = sigmoid((pred_i - pred_j) / τ)   → 期望位置：1 + Σ_j p_ij
        pred_diff = predictions.unsqueeze(1) - predictions.unsqueeze(0)   # [n, n]
        pred_p = torch.sigmoid(pred_diff / self.temperature)             # 每个元素代表 i 比 j 大的概率
        pred_ranks = torch.sum(pred_p, dim=1) + 1.0                      # 1-based 期望排名

        # 3. 计算平滑 DCG
        gains = torch.pow(2.0, targets) - 1.0
        smooth_discounts = 1.0 / torch.log2(pred_ranks + 1.0)
        approx_dcg = torch.sum(gains * smooth_discounts)

        # 4. 归一化得到 ApproxNDCG，损失 = 1 - ApproxNDCG
        approx_ndcg = approx_dcg / ideal_dcg
        loss = 1.0 - approx_ndcg
        return loss

class NeuralNDCGLoss(nn.Module):
    """
    基于平滑排序近似的 Listwise 损失，直接使用原始收益率作为增益。
    与 ApproxNDCG 不同，它不需要非负的增益函数，天然支持正负对数收益率。

    损失 = - Σ_i (y_i / log₂( rank_i + 1 ))
    其中 rank_i 是通过 sigmoid 近似得到的平滑预测排名。

    优化目标：让模型把高收益股票的预测分数推高（获得更小的排名，更大的折扣），
    把低收益/负收益股票的分数压低（获得更大的排名，更小的折扣）。
    """
    def __init__(self, temperature: float = 0.5, k: Optional[int] = None, eps: float = 1e-10):
        """
        Args:
            temperature: 平滑温度，越小越接近硬排序，但梯度越稀疏
            k: 可选，只关注前 k 个结果（暂未实现，保留接口）
            eps: 数值稳定项
        """
        super().__init__()
        self.temperature = temperature
        self.k = k
        self.eps = eps

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            predictions: [n] 模型预测的排序分数（未归一化 logits）
            targets:     [n] 真实收益率（可以是任意实数，越大越好）
            mask:        [n] 布尔掩码，True 表示有效样本
        Returns:
            标量损失
        """
        # 数值保护
        predictions = torch.nan_to_num(predictions, nan=0.0, posinf=10.0, neginf=-10.0)
        targets = torch.nan_to_num(targets, nan=0.0, posinf=10.0, neginf=-10.0)

        if mask is not None:
            predictions = predictions[mask]
            targets = targets[mask]

        n = predictions.shape[0]
        if n < 2:
            return torch.tensor(0.0, device=predictions.device, requires_grad=True)

        # 可选 k，这里暂不实现具体 top-k 截断，保留参数以便后续扩展
        # k = min(self.k or n, n)

        # ----- 核心：计算平滑预测排名 -----
        # rank_i = 1 + Σ_{j≠i} sigmoid( (pred_j - pred_i) / τ )
        # 如果 pred_i 很大，则大部分 (pred_j - pred_i) 为负，sigmoid 接近 0，排名接近 1（最好）
        # 如果 pred_i 很小，则大部分 sigmoid 接近 1，排名接近 n（最差）
        diff = predictions.unsqueeze(1) - predictions.unsqueeze(0)   # [n, n]  (i, j) = pred_i - pred_j
        # 注意：我们要计算的是 P(pred_j > pred_i) = sigmoid( (pred_j - pred_i) / τ )
        # 所以矩阵方向应为 pred_j - pred_i，即 -diff.T，或直接用 preds.unsqueeze(0) - preds.unsqueeze(1)
        # 这里直接用：p_ij = sigmoid( (pred_j - pred_i) / τ )
        p_ij = torch.sigmoid((predictions.unsqueeze(0) - predictions.unsqueeze(1)) / self.temperature)  # [n, n]
        # p_ij: 样本 j 比样本 i 大的概率，即 j 应该排在 i 前面的概率
        # 那么样本 i 的排名 = 1 + Σ_{j} p_ij   （越好的样本 i，p_ij 整体越小，排名越小）
        # 去除对角元素（自身比较）的贡献（0.5）
        diag_mask = torch.eye(n, device=predictions.device, dtype=torch.bool)
        p_no_diag = p_ij.masked_fill(diag_mask, 0.0)   # 去掉对角线
        ranks = 1.0 + p_no_diag.sum(dim=1)              # 平滑排名，值域 [1, n]

        # ----- 折扣因子 -----
        # 使用标准 DCG 折扣：disc_i = 1 / log2(rank_i + 1)
        discounts = 1.0 / torch.log2(ranks + 1.0 + self.eps)

        # ----- 计算加权和 -----
        # 我们希望最大化 DCG = Σ_i y_i * disc_i
        # 因此损失 = -DCG
        dcg = (targets * discounts).sum()
        loss = -dcg

        return loss


class RankNetLoss(nn.Module):
    """Pairwise排序损失，对标签噪声更鲁棒"""

    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, predictions, targets):
        n = predictions.shape[0]
        pred_diff = predictions.unsqueeze(1) - predictions.unsqueeze(0)
        target_diff = targets.unsqueeze(1) - targets.unsqueeze(0)
        mask = target_diff > 0
        if mask.sum() == 0:
            return torch.tensor(0.0, device=predictions.device)
        # 给真实排序靠前的 pair 更高的权重
        # 一种简单方法：用 target 的指数作为权重
        weights = torch.exp(targets.unsqueeze(1) - targets.unsqueeze(0))  # 正收益差的权重更大
        weights = weights[mask]
        loss = - (weights * torch.log(torch.sigmoid(pred_diff[mask] / self.temperature))).mean()
        return loss


class StableListwiseSoftmaxLoss(nn.Module):
    """
    基于 softmax 交叉熵的 listwise 排序损失。
    将真实收益率通过 softmax 转换为理想排序分布，然后最小化预测分布与它的交叉熵。
    天然支持任意实数 relevance，无需非负假设，数值稳定。

    优点：
    - 预测 logits 被 softmax 限制为概率分布，不会出现极端值
    - 交叉熵提供自然的上界，避免梯度爆炸
    - 温度参数可调节排序灵敏度
    """

    def __init__(self, temperature: float = 1.0, eps: float = 1e-10):
        super().__init__()
        self.temperature = temperature
        self.eps = eps

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            predictions: [n] 模型预测的 logits（无需经过 sigmoid）
            targets:     [n] 真实收益率，可以是任意实数（越大越好）
            mask:        [n] 布尔掩码，True 表示有效样本
        Returns:
            标量损失
        """
        # 数值保护
        predictions = torch.nan_to_num(predictions, nan=0.0, posinf=10.0, neginf=-10.0)
        targets = torch.nan_to_num(targets, nan=0.0, posinf=10.0, neginf=-10.0)

        if mask is not None:
            predictions = predictions[mask]
            targets = targets[mask]

        n = predictions.shape[0]
        if n < 2:
            return torch.tensor(0.0, device=predictions.device, requires_grad=True)

        # --- 构建理想分布（基于 real returns） ---
        # 使用 exp(returns / τ) 将收益率映射到正权重，然后 softmax 得到分布。
        # 即使有负数，exp 后也为正，softmax 能保留相对顺序。
        # 为防止数值溢出，先减去最大值
        scaled_targets = targets / self.temperature
        scaled_targets = scaled_targets - scaled_targets.max()
        ideal_probs = torch.softmax(scaled_targets, dim=0)

        # --- 预测分布 ---
        # 使用 log_softmax，便于计算交叉熵，数值更稳定
        pred_log_probs = torch.log_softmax(predictions / self.temperature, dim=0)

        # --- 交叉熵损失 ---
        loss = - (ideal_probs * pred_log_probs).sum()
        return loss

class ListMLELoss(nn.Module):
    """
    向量化 ListMLE 损失，使用 log_cumsum_exp 技巧。
    """
    def __init__(self, temperature: float = 1.0, eps: float = 1e-10):
        super().__init__()
        self.temperature = temperature
        self.eps = eps

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        predictions = torch.nan_to_num(predictions, nan=0.0, posinf=10.0, neginf=-10.0)
        targets = torch.nan_to_num(targets, nan=0.0, posinf=10.0, neginf=-10.0)
        if mask is not None:
            predictions = predictions[mask]
            targets = targets[mask]

        n = predictions.shape[0]
        if n < 2:
            return torch.tensor(0.0, device=predictions.device, requires_grad=True)

        # 按真实收益降序排序预测分数
        _, desc_idx = torch.sort(targets, descending=True)
        sorted_preds = predictions[desc_idx] / self.temperature

        # 计算 log_cumsum_exp 从后向前
        log_cumsum = torch.logcumsumexp(sorted_preds.flip(0), dim=0).flip(0)  # 倒序累积，再翻转回来
        # 每个位置 i 的对数似然 = sorted_preds[i] - log_cumsum[i]
        # loss = - (sorted_preds[:-1] - log_cumsum[:-1]).mean()  # 忽略最后一项（分母只剩自己，log似然为0）

        ## 基于 TopK 的ListMLE
        K = min(n-1, 20)  # 只关心前20个位置
        loss = - (sorted_preds[:K] - log_cumsum[:K]).mean()
        return loss

# ======================== 特征分组自动分类器 ========================

class PairwiseLogisticLoss(nn.Module):
    """Binary logistic ranking loss over positive and negative score sets."""

    def __init__(self, temperature: float = 1.0):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(
        self,
        positive_scores: torch.Tensor,
        negative_scores: torch.Tensor,
    ) -> torch.Tensor:
        differences = positive_scores.unsqueeze(1) - negative_scores.unsqueeze(0)
        return -F.logsigmoid(differences / self.temperature).mean()


__all__ = [
    "ListwiseRankingLoss",
    "ApproxNDCGLoss",
    "NeuralNDCGLoss",
    "RankNetLoss",
    "StableListwiseSoftmaxLoss",
    "ListMLELoss",
    "PairwiseLogisticLoss",
]
