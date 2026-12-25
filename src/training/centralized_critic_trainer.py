"""Training and calibration helpers for centralized hierarchical critics.

The trainer consumes targets produced from recorded account returns and their
time-scale-specific bootstraps. Counterfactual labels are optional and must
come from actual alternate-action environment rollouts; factual account
returns are never copied onto unobserved counterfactual actions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
from torch import nn

from src.position_manage.models.hierarchical_rl.centralized_critic import HighActionSetCritic, LowFactorCritic


def _finite(name: str, value: torch.Tensor) -> None:
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")


def _masked_mse(prediction: torch.Tensor, target: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes differ")
    if mask is None:
        _finite("target", target)
        return torch.nn.functional.mse_loss(prediction, target)
    if mask.shape != target.shape:
        raise ValueError("loss mask must match target shape")
    valid = mask.bool()
    if not valid.any():
        return prediction.sum() * 0.0
    _finite("active targets", target[valid])
    return torch.nn.functional.mse_loss(prediction[valid], target[valid])


def _calibration(prediction: torch.Tensor, target: torch.Tensor,
                 mask: Optional[torch.Tensor], bins: int) -> Dict[str, Any]:
    if bins <= 0:
        raise ValueError("calibration bins must be positive")
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes differ")
    valid = torch.ones_like(target, dtype=torch.bool) if mask is None else mask.bool()
    if valid.shape != target.shape:
        raise ValueError("calibration mask must match target shape")
    prediction = prediction.detach()[valid].reshape(-1).double()
    target = target.detach()[valid].reshape(-1).double()
    if prediction.numel() == 0:
        return {"count": 0, "mae": None, "rmse": None, "bins": []}
    _finite("calibration predictions", prediction)
    _finite("calibration targets", target)
    error = prediction - target
    # Equal-count bins are more informative than fixed-width bins for value
    # estimates whose scale changes over training windows.
    order = torch.argsort(prediction)
    chunks = torch.tensor_split(order, min(bins, prediction.numel()))
    calibrated_bins = []
    for indices in chunks:
        if not indices.numel():
            continue
        p = prediction[indices]
        y = target[indices]
        calibrated_bins.append({
            "count": int(indices.numel()),
            "prediction_mean": float(p.mean()),
            "target_mean": float(y.mean()),
            "absolute_calibration_error": float((p.mean() - y.mean()).abs()),
        })
    return {
        "count": int(prediction.numel()),
        "mae": float(error.abs().mean()),
        "rmse": float(error.square().mean().sqrt()),
        "bins": calibrated_bins,
    }


def _mean_variance(value: torch.Tensor, mask: Optional[torch.Tensor] = None) -> float:
    if mask is not None:
        value = value[mask.bool()]
    if value.numel() <= 1:
        return 0.0
    return float(value.detach().double().var(unbiased=False))


@dataclass
class CriticTrainResult:
    metrics: Dict[str, Any]


class CentralizedCriticTrainer:
    """Optimize high/low critics and report calibration diagnostics.

    High-level targets are option-scale discounted account returns plus the
    declared K-step bootstrap. Low-level targets are daily account-return
    targets. A caller may supply richer candidate-factor targets only when
    those targets were generated from recorded alternate executions.
    """

    def __init__(self, high_critic: HighActionSetCritic,
                 low_critic: LowFactorCritic, *, lr: float = 3e-4,
                 value_coefficient: float = 1.0,
                 counterfactual_coefficient: float = 1.0,
                 calibration_bins: int = 10,
                 max_grad_norm: float = 1.0):
        if lr <= 0 or value_coefficient < 0 or counterfactual_coefficient < 0:
            raise ValueError("learning rate must be positive and loss coefficients non-negative")
        if calibration_bins <= 0 or max_grad_norm <= 0:
            raise ValueError("calibration_bins and max_grad_norm must be positive")
        self.high_critic = high_critic
        self.low_critic = low_critic
        self.high_optimizer = torch.optim.Adam(high_critic.parameters(), lr=lr)
        self.low_optimizer = torch.optim.Adam(low_critic.parameters(), lr=lr)
        self.value_coefficient = value_coefficient
        self.counterfactual_coefficient = counterfactual_coefficient
        self.calibration_bins = calibration_bins
        self.max_grad_norm = max_grad_norm

    def update_high(self, *, global_state: torch.Tensor,
                    candidate_features: torch.Tensor, actions: torch.Tensor,
                    option_target: torch.Tensor,
                    candidate_mask: Optional[torch.Tensor] = None,
                    valid_actions: Optional[torch.Tensor] = None,
                    counterfactual_targets: Optional[torch.Tensor] = None,
                    counterfactual_target_mask: Optional[torch.Tensor] = None,
                    chunk_size: int = 4096) -> CriticTrainResult:
        """Update factual high Q/V; optionally fit observed counterfactuals.

        ``counterfactual_targets`` and its mask have shape [B,N,A] and are
        accepted only for alternate executions that have actual outcome data.
        """
        if option_target.ndim != 1 or option_target.shape[0] != global_state.shape[0]:
            raise ValueError("option_target must have shape [B]")
        _finite("option_target", option_target)
        if candidate_mask is None:
            candidate_mask = torch.ones_like(actions, dtype=torch.bool)
        else:
            candidate_mask = candidate_mask.bool()
        factual_q = self.high_critic(global_state, candidate_features, actions,
                                     candidate_mask)
        state_value = self.high_critic.value(global_state)
        q_loss = torch.nn.functional.mse_loss(factual_q, option_target)
        v_loss = torch.nn.functional.mse_loss(state_value, option_target)
        cf_loss = factual_q.new_zeros(())
        cf_count = 0
        if counterfactual_targets is not None:
            if counterfactual_target_mask is None or valid_actions is None:
                raise ValueError("counterfactual targets require explicit target and legal-action masks")
            expected_shape = (*actions.shape, self.high_critic.action_count)
            if counterfactual_targets.shape != expected_shape or counterfactual_target_mask.shape != expected_shape:
                raise ValueError("counterfactual targets/mask must have shape [B,N,A]")
            valid_actions = valid_actions.bool()
            cf_mask = counterfactual_target_mask.bool()
            if valid_actions.shape != expected_shape or (cf_mask & ~valid_actions).any():
                raise ValueError("counterfactual labels must be a subset of legal actions")
            cf_mask = cf_mask & candidate_mask.unsqueeze(-1)
            if cf_mask.any():
                cf_values = self.high_critic.counterfactual_q(
                    global_state, candidate_features, actions,
                    candidate_mask=candidate_mask, valid_actions=valid_actions,
                    chunk_size=chunk_size)
                cf_loss = _masked_mse(cf_values, counterfactual_targets, cf_mask)
                cf_count = int(cf_mask.sum())
        loss = q_loss + self.value_coefficient * v_loss + self.counterfactual_coefficient * cf_loss
        self.high_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.high_critic.parameters(), self.max_grad_norm)
        self.high_optimizer.step()
        with torch.no_grad():
            diagnostics = {
                "loss": float(loss.detach()),
                "factual_q_loss": float(q_loss.detach()),
                "value_loss": float(v_loss.detach()),
                "counterfactual_loss": float(cf_loss.detach()),
                "counterfactual_supervised_count": cf_count,
                "factual_q_calibration": _calibration(
                    factual_q, option_target, None, self.calibration_bins),
                "value_calibration": _calibration(
                    state_value, option_target, None, self.calibration_bins),
                "factual_q_td_error_variance": _mean_variance(factual_q - option_target),
            }
        return CriticTrainResult(diagnostics)

    def update_low(self, *, global_state: torch.Tensor,
                   candidate_features: torch.Tensor, high_actions: torch.Tensor,
                   prefix_features: torch.Tensor, low_action_features: torch.Tensor,
                   daily_target: torch.Tensor,
                   factor_mask: Optional[torch.Tensor] = None,
                   value_target: Optional[torch.Tensor] = None) -> CriticTrainResult:
        """Update per-factor Q/V with daily return targets and report TD error."""
        if daily_target.ndim != 2:
            raise ValueError("daily_target must have shape [B,N]")
        if value_target is None:
            value_target = daily_target
        if value_target.shape != daily_target.shape:
            raise ValueError("value_target must match daily_target [B,N]")
        if factor_mask is None:
            factor_mask = torch.ones_like(daily_target, dtype=torch.bool)
        else:
            factor_mask = factor_mask.bool()
        if factor_mask.shape != daily_target.shape:
            raise ValueError("factor_mask must match daily_target [B,N]")
        if not factor_mask.any():
            raise ValueError("active daily targets are required for a critic update")
        _finite("active daily targets", daily_target[factor_mask])
        _finite("active value targets", value_target[factor_mask])
        q_values = self.low_critic(global_state, candidate_features, high_actions,
                                   prefix_features, low_action_features)
        values = self.low_critic.value(global_state, candidate_features,
                                       high_actions, prefix_features)
        q_loss = _masked_mse(q_values, daily_target, factor_mask)
        v_loss = _masked_mse(values, value_target, factor_mask)
        loss = q_loss + self.value_coefficient * v_loss
        self.low_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.low_critic.parameters(), self.max_grad_norm)
        self.low_optimizer.step()
        with torch.no_grad():
            td_error = q_values - daily_target
            value_error = values - value_target
            diagnostics = {
                "loss": float(loss.detach()),
                "factual_q_loss": float(q_loss.detach()),
                "value_loss": float(v_loss.detach()),
                "active_factor_count": int(factor_mask.sum()),
                "q_calibration": _calibration(q_values, daily_target, factor_mask,
                                               self.calibration_bins),
                "value_calibration": _calibration(values, value_target, factor_mask,
                                                    self.calibration_bins),
                "td_error_variance": _mean_variance(td_error, factor_mask),
                "estimated_advantage_variance": _mean_variance(q_values - values,
                                                                 factor_mask),
            }
        return CriticTrainResult(diagnostics)

    @torch.no_grad()
    def high_counterfactual_advantages(self, *, global_state: torch.Tensor,
                                       candidate_features: torch.Tensor,
                                       actions: torch.Tensor,
                                       action_probabilities: torch.Tensor,
                                       candidate_mask: Optional[torch.Tensor] = None,
                                       valid_actions: Optional[torch.Tensor] = None,
                                       chunk_size: int = 4096) -> torch.Tensor:
        """Get critic-based one-candidate contrasts for actor updates.

        These are learned counterfactual estimates, not measured per-stock
        causal returns. Their validation stability must be reported separately.
        """
        return self.high_critic.counterfactual_advantages(
            global_state, candidate_features, actions, action_probabilities,
            candidate_mask=candidate_mask, valid_actions=valid_actions,
            chunk_size=chunk_size)

    @torch.no_grad()
    def low_factor_advantages(self, *, global_state: torch.Tensor,
                              candidate_features: torch.Tensor,
                              high_actions: torch.Tensor,
                              prefix_features: torch.Tensor,
                              low_action_features: torch.Tensor,
                              factor_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return detached ``Q_L - V_L`` per valid allocation factor."""
        q_values = self.low_critic(global_state, candidate_features, high_actions,
                                   prefix_features, low_action_features)
        values = self.low_critic.value(global_state, candidate_features,
                                       high_actions, prefix_features)
        advantage = q_values - values
        if factor_mask is not None:
            if factor_mask.shape != advantage.shape:
                raise ValueError("factor_mask must match [B,N] advantages")
            advantage = torch.where(factor_mask.bool(), advantage,
                                    torch.zeros_like(advantage))
        _finite("low factor advantages", advantage)
        return advantage

