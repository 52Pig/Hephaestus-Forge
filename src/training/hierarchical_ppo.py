"""PPO updates using factor-level clipping for hierarchical policies."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
import torch
from torch import nn


@dataclass
class PPOConfig:
    clip_epsilon: float = .2
    value_coefficient: float = .5
    entropy_coefficient: float = .01
    max_grad_norm: float = .5


class HierarchicalPPO:
    def __init__(self, policy: nn.Module, lr: float = 3e-4, config: PPOConfig | None = None):
        self.policy = policy
        self.config = config or PPOConfig()
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    def update_factor(self, new_log_prob: torch.Tensor, old_log_prob: torch.Tensor,
                      advantage: torch.Tensor, value: torch.Tensor,
                      value_target: torch.Tensor, entropy: torch.Tensor | None = None) -> Dict[str,float]:
        cfg=self.config
        if new_log_prob.shape != old_log_prob.shape or advantage.shape != new_log_prob.shape:
            raise ValueError("factor log-probabilities and advantages must have identical shape")
        ratio=torch.exp(torch.clamp(new_log_prob-old_log_prob, -20, 20))
        s1=ratio*advantage
        s2=torch.clamp(ratio,1-cfg.clip_epsilon,1+cfg.clip_epsilon)*advantage
        policy_loss=-torch.minimum(s1,s2).mean()
        value_loss=torch.nn.functional.mse_loss(value,value_target)
        entropy_term=entropy.mean() if entropy is not None else torch.zeros((),device=value.device)
        loss=policy_loss+cfg.value_coefficient*value_loss-cfg.entropy_coefficient*entropy_term
        self.optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(),cfg.max_grad_norm)
        self.optimizer.step()
        return {"loss":float(loss.detach()),"policy_loss":float(policy_loss.detach()),
                "value_loss":float(value_loss.detach()),"entropy":float(entropy_term.detach()),
                "approx_kl":float(((ratio-1)-(new_log_prob-old_log_prob)).mean().detach()),
                "clip_fraction":float(((ratio-1).abs()>cfg.clip_epsilon).float().mean().detach())}

    def update_factorized(self, new_log_prob_terms: torch.Tensor,
                          old_log_prob_terms: torch.Tensor,
                          advantage: torch.Tensor, value: torch.Tensor,
                          value_target: torch.Tensor,
                          entropy_terms: torch.Tensor | None = None,
                          factor_mask: torch.Tensor | None = None) -> Dict[str, float]:
        """Update PPO with a separately clipped ratio for each action factor.

        Log-probability tensors are ``[batch, factors]``. ``advantage`` may
        be one scalar per transition (broadcast to active factors for the
        joint-advantage baseline) or a factor-level ``[batch, factors]``
        tensor from a centralized/counterfactual critic. Joint log-probability
        remains useful for replay auditing, but the high-dimensional actor
        objective clips local factor ratios as defined by the specification.
        """
        if new_log_prob_terms.shape != old_log_prob_terms.shape or new_log_prob_terms.ndim != 2:
            raise ValueError("factor log-probabilities must be matching [batch, factors] tensors")
        batch, factors = new_log_prob_terms.shape
        if advantage.ndim == 1 and advantage.shape[0] == batch:
            factor_advantage = advantage.unsqueeze(1).expand(batch, factors)
        elif advantage.shape == new_log_prob_terms.shape:
            factor_advantage = advantage
        else:
            raise ValueError("advantage must be [batch] or match [batch, factors]")
        if value.ndim != 1 or value.shape[0] != batch or value_target.shape != value.shape:
            raise ValueError("value and value_target must have one value per transition")
        declared = torch.ones_like(new_log_prob_terms, dtype=torch.bool)
        if factor_mask is not None:
            if factor_mask.shape != new_log_prob_terms.shape:
                raise ValueError("factor_mask must match factor log-probability shape")
            declared = factor_mask.bool()
        finite = (torch.isfinite(old_log_prob_terms) & torch.isfinite(new_log_prob_terms)
                  & torch.isfinite(factor_advantage))
        if (declared & ~finite).any():
            raise ValueError("active factor log-probabilities and advantages must be finite")
        valid = declared & finite
        valid_rows = valid.any(dim=-1)
        if not valid_rows.any():
            raise ValueError("factor batch contains no finite action terms")
        # Masked autoregressive factors may be represented by NaN when an
        # action was ineligible. Remove them *before* arithmetic: computing a
        # NaN ratio and indexing it away later can still poison backward().
        safe_new = torch.where(valid, new_log_prob_terms, torch.zeros_like(new_log_prob_terms))
        safe_old = torch.where(valid, old_log_prob_terms, torch.zeros_like(old_log_prob_terms))
        safe_advantage = torch.where(valid, factor_advantage, torch.zeros_like(factor_advantage))
        if not torch.isfinite(value).all() or not torch.isfinite(value_target).all():
            raise ValueError("critic values and targets must be finite")
        log_ratio = safe_new - safe_old
        ratio = torch.exp(torch.clamp(log_ratio, -20, 20))
        clipped = torch.clamp(ratio, 1-self.config.clip_epsilon,
                              1+self.config.clip_epsilon)
        objective = torch.minimum(ratio * safe_advantage,
                                  clipped * safe_advantage)
        policy_loss = -objective[valid].mean()
        value_loss = torch.nn.functional.mse_loss(value, value_target)
        if entropy_terms is None:
            entropy = torch.zeros((), device=value.device)
        else:
            if entropy_terms.shape != new_log_prob_terms.shape:
                raise ValueError("entropy terms must match factor log-probability shape")
            if (valid & ~torch.isfinite(entropy_terms)).any():
                raise ValueError("active factor entropy terms must be finite")
            safe_entropy = torch.where(valid, entropy_terms, torch.zeros_like(entropy_terms))
            entropy = safe_entropy[valid].mean()
        loss = (policy_loss + self.config.value_coefficient * value_loss
                - self.config.entropy_coefficient * entropy)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
        self.optimizer.step()
        delta = log_ratio[valid]
        return {"loss": float(loss.detach()), "policy_loss": float(policy_loss.detach()),
                "value_loss": float(value_loss.detach()), "entropy": float(entropy.detach()),
                "approx_kl": float((((ratio[valid] - 1) - delta).mean()).detach()),
                "clip_fraction": float(((ratio[valid] - 1).abs() > self.config.clip_epsilon).float().mean().detach()),
                "factor_count": float(valid.sum().detach())}

    @staticmethod
    def normalize_advantage(x: torch.Tensor, eps: float=1e-8)->torch.Tensor:
        return (x-x.mean())/(x.std(unbiased=False)+eps)

    @staticmethod
    def normalize_factor_advantage(x: torch.Tensor, mask: torch.Tensor,
                                   eps: float = 1e-8) -> torch.Tensor:
        """Normalize only valid factor advantages and zero masked entries."""
        if x.ndim != 2 or mask.shape != x.shape:
            raise ValueError("factor advantages and mask must be matching [batch, factors]")
        valid = mask.bool()
        if not valid.any() or not torch.isfinite(x[valid]).all():
            raise ValueError("valid factor advantages must be non-empty and finite")
        values = x[valid]
        normalized = (x - values.mean()) / (values.std(unbiased=False) + eps)
        return torch.where(valid, normalized, torch.zeros_like(normalized))
