"""Set-based centralized critics for high- and low-level policy credit assignment.

The high-level action-set critic encodes each candidate/action pair once and
uses a permutation-invariant sum. Counterfactual action values replace one
candidate embedding at a time and are evaluated in bounded chunks.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim), nn.Tanh(),
        nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        nn.Linear(hidden_dim, output_dim),
    )


class HighActionSetCritic(nn.Module):
    """Predict V_H(s) and Q_H(s, a) for a variable-size candidate set."""

    def __init__(self, global_dim: int, candidate_dim: int, hidden_dim: int = 128,
                 action_count: int = 3):
        super().__init__()
        if min(global_dim, candidate_dim, hidden_dim, action_count) <= 0:
            raise ValueError("critic dimensions and action_count must be positive")
        self.action_count = action_count
        self.hidden_dim = hidden_dim
        self.global_encoder = _mlp(global_dim, hidden_dim, hidden_dim)
        self.action_embedding = nn.Embedding(action_count, hidden_dim)
        self.phi = _mlp(candidate_dim + hidden_dim, hidden_dim, hidden_dim)
        self.rho = _mlp(hidden_dim * 2, hidden_dim, 1)
        self.value_net = _mlp(global_dim, hidden_dim, 1)

    def value(self, global_state: torch.Tensor) -> torch.Tensor:
        return self.value_net(global_state).squeeze(-1)

    def encode_candidates(self, candidate_features: torch.Tensor,
                          actions: torch.Tensor) -> torch.Tensor:
        if candidate_features.ndim != 3 or actions.shape != candidate_features.shape[:2]:
            raise ValueError("expected candidate_features [B,N,F] and actions [B,N]")
        if actions.numel() and ((actions < 0).any() or (actions >= self.action_count).any()):
            raise ValueError("action index is outside the configured action set")
        action_features = self.action_embedding(actions.long())
        return self.phi(torch.cat((candidate_features, action_features), dim=-1))

    def forward(self, global_state: torch.Tensor, candidate_features: torch.Tensor,
                actions: torch.Tensor, candidate_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if global_state.ndim != 2 or candidate_features.ndim != 3:
            raise ValueError("expected global_state [B,G] and candidate_features [B,N,F]")
        if global_state.shape[0] != candidate_features.shape[0]:
            raise ValueError("global and candidate batch sizes differ")
        encoded = self.encode_candidates(candidate_features, actions)
        if candidate_mask is not None:
            if candidate_mask.shape != actions.shape:
                raise ValueError("candidate_mask must match actions [B,N]")
            encoded = encoded * candidate_mask.to(encoded.dtype).unsqueeze(-1)
        pooled = encoded.sum(dim=1)
        global_encoded = self.global_encoder(global_state)
        return self.rho(torch.cat((global_encoded, pooled), dim=-1)).squeeze(-1)

    def counterfactual_q(self, global_state: torch.Tensor,
                         candidate_features: torch.Tensor, actions: torch.Tensor,
                         candidate_mask: Optional[torch.Tensor] = None,
                         valid_actions: Optional[torch.Tensor] = None,
                         chunk_size: int = 4096) -> torch.Tensor:
        """Return Q for every legal single-candidate action replacement.

        Output shape is [B,N,A]. Invalid candidate/action cells are zero and
        must be excluded by the caller's explicit validity mask. ``chunk_size``
        bounds temporary replacement tensors for large candidate universes.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if global_state.ndim != 2 or candidate_features.ndim != 3:
            raise ValueError("expected global_state [B,G], candidate_features [B,N,F]")
        batch, count, _ = candidate_features.shape
        if actions.shape != (batch, count) or global_state.shape[0] != batch:
            raise ValueError("actions/global state do not align with candidate set")
        if candidate_mask is None:
            candidate_mask = torch.ones_like(actions, dtype=torch.bool)
        else:
            candidate_mask = candidate_mask.bool()
            if candidate_mask.shape != actions.shape:
                raise ValueError("candidate_mask must match actions [B,N]")
        if valid_actions is None:
            valid_actions = torch.ones((batch, count, self.action_count),
                                       dtype=torch.bool, device=actions.device)
        else:
            valid_actions = valid_actions.bool()
            if valid_actions.shape != (batch, count, self.action_count):
                raise ValueError("valid_actions must have shape [B,N,A]")
        if (candidate_mask & ~valid_actions.any(dim=-1)).any():
            raise ValueError("every active candidate needs at least one legal action")

        factual = self.encode_candidates(candidate_features, actions.long())
        factual = factual * candidate_mask.to(factual.dtype).unsqueeze(-1)
        pooled = factual.sum(dim=1)
        global_encoded = self.global_encoder(global_state)
        total = batch * count * self.action_count
        output = candidate_features.new_zeros((batch, count, self.action_count))
        # Flatten in deterministic [batch, candidate, action] order.
        flat_valid = (candidate_mask.unsqueeze(-1) & valid_actions).reshape(-1)
        flat_indices = torch.nonzero(flat_valid, as_tuple=False).flatten()
        for start in range(0, flat_indices.numel(), chunk_size):
            flat = flat_indices[start:start + chunk_size]
            b_idx = torch.div(flat, count * self.action_count, rounding_mode="floor")
            remainder = flat % (count * self.action_count)
            n_idx = torch.div(remainder, self.action_count, rounding_mode="floor")
            a_idx = remainder % self.action_count
            replacement = self.phi(torch.cat((candidate_features[b_idx, n_idx],
                                              self.action_embedding(a_idx)), dim=-1))
            replacement_pool = (pooled[b_idx] - factual[b_idx, n_idx] + replacement)
            q = self.rho(torch.cat((global_encoded[b_idx], replacement_pool), dim=-1)).squeeze(-1)
            output.view(-1)[flat] = q
        return output

    def counterfactual_advantages(self, global_state: torch.Tensor,
                                  candidate_features: torch.Tensor,
                                  actions: torch.Tensor,
                                  action_probabilities: torch.Tensor,
                                  candidate_mask: Optional[torch.Tensor] = None,
                                  valid_actions: Optional[torch.Tensor] = None,
                                  chunk_size: int = 4096) -> torch.Tensor:
        """Compute detached per-candidate Q minus policy-expected counterfactual Q."""
        if action_probabilities.shape != (*actions.shape, self.action_count):
            raise ValueError("action_probabilities must have shape [B,N,A]")
        if valid_actions is None:
            valid_actions = torch.ones_like(action_probabilities, dtype=torch.bool)
        else:
            valid_actions = valid_actions.bool()
        if candidate_mask is None:
            candidate_mask = torch.ones_like(actions, dtype=torch.bool)
        else:
            candidate_mask = candidate_mask.bool()
        probs = action_probabilities.detach()
        if not torch.isfinite(probs).all() or (probs < 0).any():
            raise ValueError("action probabilities must be finite and non-negative")
        if (probs.masked_select(~valid_actions).abs() > 1e-6).any():
            raise ValueError("invalid actions must have zero policy probability")
        sums = probs.sum(dim=-1)
        if not torch.allclose(sums[candidate_mask], torch.ones_like(sums[candidate_mask]),
                              atol=1e-4, rtol=1e-4):
            raise ValueError("legal action probabilities must sum to one")
        q_cf = self.counterfactual_q(global_state, candidate_features, actions,
                                     candidate_mask, valid_actions, chunk_size)
        q_actual = self(global_state, candidate_features, actions, candidate_mask)
        baseline = (probs * q_cf).sum(dim=-1)
        advantage = q_actual.unsqueeze(-1) - baseline
        return torch.where(candidate_mask, advantage, torch.zeros_like(advantage)).detach()


class LowFactorCritic(nn.Module):
    """Estimate Q and V per autoregressive allocation factor.

    ``prefix_features`` must contain the saved pre-factor state (including
    remaining exposure/industry capacity and a summary of earlier weights).
    ``low_action_features`` convention is [gate, sampled fraction].
    """

    def __init__(self, global_dim: int, candidate_dim: int, prefix_dim: int = 3,
                 hidden_dim: int = 128, high_action_count: int = 3):
        super().__init__()
        if min(global_dim, candidate_dim, prefix_dim, hidden_dim, high_action_count) <= 0:
            raise ValueError("critic dimensions must be positive")
        self.high_action_embedding = nn.Embedding(high_action_count, hidden_dim)
        base_dim = global_dim + candidate_dim + prefix_dim + hidden_dim
        self.value_net = _mlp(base_dim, hidden_dim, 1)
        self.q_net = _mlp(base_dim + 2, hidden_dim, 1)

    def _base(self, global_state: torch.Tensor, candidate_features: torch.Tensor,
              high_actions: torch.Tensor, prefix_features: torch.Tensor) -> torch.Tensor:
        if global_state.ndim != 2 or candidate_features.ndim != 3:
            raise ValueError("expected global [B,G] and candidate [B,N,F] tensors")
        batch, count, _ = candidate_features.shape
        if global_state.shape[0] != batch or high_actions.shape != (batch, count):
            raise ValueError("global state/high actions do not align with candidates")
        if prefix_features.ndim != 3 or prefix_features.shape[:2] != (batch, count):
            raise ValueError("prefix_features must have shape [B,N,P]")
        global_expanded = global_state.unsqueeze(1).expand(-1, count, -1)
        high = self.high_action_embedding(high_actions.long())
        return torch.cat((global_expanded, candidate_features, prefix_features, high), dim=-1)

    def value(self, global_state: torch.Tensor, candidate_features: torch.Tensor,
              high_actions: torch.Tensor, prefix_features: torch.Tensor) -> torch.Tensor:
        return self.value_net(self._base(global_state, candidate_features,
                                         high_actions, prefix_features)).squeeze(-1)

    def forward(self, global_state: torch.Tensor, candidate_features: torch.Tensor,
                high_actions: torch.Tensor, prefix_features: torch.Tensor,
                low_action_features: torch.Tensor) -> torch.Tensor:
        base = self._base(global_state, candidate_features, high_actions, prefix_features)
        if low_action_features.shape != (*base.shape[:2], 2):
            raise ValueError("low_action_features must have shape [B,N,2]")
        return self.q_net(torch.cat((base, low_action_features), dim=-1)).squeeze(-1)
