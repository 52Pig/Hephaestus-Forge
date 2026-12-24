"""Policy-gradient objectives for grouped offline ranking and RL training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F



@dataclass(frozen=True)
class GRPOConfig:
    """Framework-level defaults for grouped policy objectives."""

    min_samples_per_day: int = 2
    grpo_clip_ratio: float = 0.2
    grpo_kl_coefficient: float = 0.01
    entropy_coefficient: float = 0.0
    grpo_kl_coef: float = 0.01

    @property
    def entropy_coef(self) -> float:
        return self.entropy_coefficient


@dataclass
class GRPOLossOutput:
    loss: torch.Tensor
    policy_loss: torch.Tensor
    kl_loss: torch.Tensor
    num_groups: int
    num_samples: int


def _group_indices_by_date(dates: Sequence[str]) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {}
    for index, date in enumerate(dates):
        groups.setdefault(date, []).append(index)
    return groups


def grpo_listwise_objective(
    scores: torch.Tensor,
    dates: Sequence[str],
    log_return: torch.Tensor,
    old_scores: Optional[torch.Tensor] = None,
    config: Optional[GRPOConfig] = None,
    *,
    head_weight_beta: Optional[float] = None,
    group_size_limit: Optional[int] = None,
) -> GRPOLossOutput:
    """Compute date-grouped GRPO with optional head weighting and group cap.

    A missing head-weight value preserves the original unweighted objective.
    A missing group-size limit preserves full-day grouping. Compatibility
    wrappers select the historical v1/v2 combination of these options.
    """
    training_cfg = config or GRPOConfig()
    device = scores.device

    policy_losses: List[torch.Tensor] = []
    kl_losses: List[torch.Tensor] = []
    num_samples_used = 0

    for indices in _group_indices_by_date(dates).values():
        if len(indices) < training_cfg.min_samples_per_day:
            continue

        if group_size_limit is not None and len(indices) > group_size_limit:
            permutation = torch.randperm(len(indices), device=device)[:group_size_limit]
            indices = [indices[index] for index in permutation.tolist()]

        index = torch.tensor(indices, device=device, dtype=torch.long)
        group_scores = scores.index_select(0, index)
        group_reward = log_return.index_select(0, index).to(group_scores.dtype)

        valid = torch.isfinite(group_reward)
        if valid.sum() < training_cfg.min_samples_per_day:
            continue
        if not valid.all():
            group_scores = group_scores[valid]
            group_reward = group_reward[valid]
            index = index[valid]

        count = index.numel()
        num_samples_used += count

        reward_mean = group_reward.mean()
        reward_std = group_reward.std(unbiased=False)
        advantage = (group_reward - reward_mean) / (reward_std + 1e-6)
        advantage = advantage.clamp(-5.0, 5.0).detach()

        head_weights = None
        if head_weight_beta is not None:
            order = group_reward.argsort(descending=True)
            rank = torch.empty(count, device=device, dtype=torch.long)
            rank[order] = torch.arange(count, device=device)
            head_weights = 1.0 / (rank.float() + head_weight_beta)
            head_weights = (head_weights / head_weights.sum()).detach()

        log_prob_new = F.log_softmax(group_scores, dim=0)
        probability_new = log_prob_new.exp()
        entropy = -(probability_new * log_prob_new).sum()

        if old_scores is not None:
            old_group_scores = old_scores.index_select(0, index).detach().clamp(-20.0, 20.0)
            log_prob_old = F.log_softmax(old_group_scores, dim=0)
            ratio = torch.exp(log_prob_new - log_prob_old).clamp(max=10.0)
            clipped_ratio = torch.clamp(
                ratio,
                1.0 - training_cfg.grpo_clip_ratio,
                1.0 + training_cfg.grpo_clip_ratio,
            )
            surrogate = torch.minimum(ratio * advantage, clipped_ratio * advantage)
            if head_weights is None:
                policy = -surrogate.mean()
            else:
                policy = -(head_weights * surrogate).sum()
            policy_losses.append(policy - training_cfg.entropy_coef * entropy)

            probability_old = log_prob_old.exp()
            kl_losses.append(
                (probability_old * (log_prob_old - log_prob_new)).sum()
            )
        else:
            if head_weights is None:
                policy = -(log_prob_new * advantage).mean()
            else:
                policy = -(head_weights * log_prob_new * advantage).sum()
            policy_losses.append(policy - training_cfg.entropy_coef * entropy)
            kl_losses.append(
                torch.zeros(1, device=device, dtype=log_prob_new.dtype).squeeze()
            )

    if not policy_losses:
        zero = scores.sum() * 0.0
        return GRPOLossOutput(
            loss=zero,
            policy_loss=zero,
            kl_loss=zero.detach(),
            num_groups=0,
            num_samples=0,
        )

    policy_loss = torch.stack(policy_losses).mean()
    kl_loss = torch.stack(kl_losses).mean()
    total_loss = policy_loss + training_cfg.grpo_kl_coef * kl_loss
    return GRPOLossOutput(
        loss=total_loss,
        policy_loss=policy_loss.detach(),
        kl_loss=kl_loss.detach(),
        num_groups=len(policy_losses),
        num_samples=num_samples_used,
    )


__all__ = ["GRPOLossOutput", "grpo_listwise_objective"]
