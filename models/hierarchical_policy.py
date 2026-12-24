"""Hierarchical categorical direction and autoregressive capped allocation policy."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional
import torch
from torch import nn
from torch.distributions import Categorical, Beta, Bernoulli


@dataclass
class HighSample:
    actions: torch.Tensor
    log_prob: torch.Tensor
    probabilities: torch.Tensor


@dataclass
class LowSample:
    weights: torch.Tensor
    log_prob: torch.Tensor
    active_mask: torch.Tensor
    permutation: torch.Tensor
    remaining_exposure: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    gate_logits: torch.Tensor
    gates: torch.Tensor
    caps: torch.Tensor
    fractions: torch.Tensor
    eligible_mask: torch.Tensor


class HierarchicalPolicy(nn.Module):
    """Shared state encoder; high categorical actor and sequential low actor.

    Direction indices are LONG=0, FLAT=1, EXIT=2. The allocation sampler
    draws a gate and a capped Beta fraction in a fixed saved permutation.
    """
    def __init__(self, market_dim: int, holding_dim: int, candidate_dim: int,
                 hidden_dim: int = 128):
        super().__init__()
        self.market_encoder = nn.Sequential(nn.Linear(market_dim + holding_dim, hidden_dim), nn.Tanh(),
                                            nn.Linear(hidden_dim, hidden_dim), nn.Tanh())
        self.high_actor = nn.Linear(hidden_dim + candidate_dim, 3)
        self.high_critic = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))
        self.low_cell = nn.GRUCell(hidden_dim + candidate_dim + 2, hidden_dim)
        self.low_init = nn.Linear(hidden_dim, hidden_dim)
        self.low_gate = nn.Linear(hidden_dim, 1)
        self.low_alpha = nn.Linear(hidden_dim, 1)
        self.low_beta = nn.Linear(hidden_dim, 1)
        self.low_critic = nn.Sequential(nn.Linear(hidden_dim * 2 + candidate_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))

    def encode(self, market: torch.Tensor, holdings: torch.Tensor) -> torch.Tensor:
        return self.market_encoder(torch.cat((market, holdings), dim=-1))

    def sample_high(self, state: torch.Tensor, candidate_features: torch.Tensor,
                    valid_actions: Optional[torch.Tensor] = None, deterministic: bool = False) -> HighSample:
        base = state.unsqueeze(-2).expand(*candidate_features.shape[:-1], state.shape[-1])
        logits = self.high_actor(torch.cat((base, candidate_features), dim=-1))
        if valid_actions is not None:
            if not valid_actions.any(dim=-1).all():
                raise ValueError("each candidate must have at least one valid direction")
            logits = logits.masked_fill(~valid_actions.bool(), torch.finfo(logits.dtype).min)
        dist = Categorical(logits=logits)
        actions = logits.argmax(-1) if deterministic else dist.sample()
        return HighSample(actions, dist.log_prob(actions), dist.probs)

    def sample_low(self, state: torch.Tensor, candidate_features: torch.Tensor,
                   eligible_mask: torch.Tensor, max_exposure: float = .80,
                   single_cap: float = .08, industry_remaining: Optional[torch.Tensor] = None,
                   industry_ids: Optional[torch.Tensor] = None,
                   permutation: Optional[torch.Tensor] = None, deterministic: bool = False) -> LowSample:
        if candidate_features.ndim != 2 or state.ndim != 1:
            raise ValueError("sample_low expects one account state and [N,F] candidates")
        n = candidate_features.shape[0]; device = candidate_features.device
        if permutation is None: permutation = torch.arange(n, device=device)
        if sorted(permutation.tolist()) != list(range(n)):
            raise ValueError("permutation must contain every candidate index exactly once")
        weights = torch.zeros(n, device=device); active = torch.zeros(n, dtype=torch.bool, device=device)
        remaining_trace = torch.zeros(n, device=device); alphas = torch.ones(n, device=device)
        betas = torch.ones(n, device=device); gates = torch.zeros(n, device=device)
        gate_logits_saved = torch.zeros(n, device=device)
        caps = torch.zeros(n, device=device); fractions = torch.zeros(n, device=device)
        logp = torch.zeros((), device=device); hidden = torch.tanh(self.low_init(state))
        remaining = torch.as_tensor(max_exposure, dtype=state.dtype, device=device)
        if industry_remaining is not None and (industry_ids is None or industry_ids.shape != (n,)):
            raise ValueError("industry_ids aligned to candidates are required with industry_remaining")
        if industry_ids is not None and industry_ids.shape != (n,):
            raise ValueError("industry_ids must have one entry per candidate")
        sector = (industry_remaining.to(device=device, dtype=state.dtype).clone()
                  if industry_remaining is not None else
                  torch.full((n,), float('inf'), device=device, dtype=state.dtype))
        for idx_t in permutation:
            i = int(idx_t.item())
            cap = torch.minimum(torch.as_tensor(single_cap, device=device, dtype=state.dtype),
                                torch.minimum(remaining, sector[i].to(state.device, state.dtype)))
            remaining_trace[i] = remaining
            if not bool(eligible_mask[i]) or cap.item() <= 0: continue
            inputs = torch.cat((state, candidate_features[i], remaining.view(1), cap.view(1))).unsqueeze(0)
            hidden = self.low_cell(inputs, hidden.unsqueeze(0)).squeeze(0)
            gate_dist = Bernoulli(logits=self.low_gate(hidden).squeeze(-1))
            gate_logits_saved[i] = self.low_gate(hidden).squeeze(-1)
            gate = (self.low_gate(hidden).squeeze(-1) >= 0).to(state.dtype) if deterministic else gate_dist.sample()
            a = torch.nn.functional.softplus(self.low_alpha(hidden).squeeze(-1)) + 1.0
            b = torch.nn.functional.softplus(self.low_beta(hidden).squeeze(-1)) + 1.0
            frac_dist = Beta(a, b)
            frac = a / (a+b) if deterministic else frac_dist.sample()
            weight = cap * gate * frac
            weights[i] = weight; active[i] = gate.bool(); gates[i] = gate; alphas[i] = a; betas[i] = b
            caps[i] = cap; fractions[i] = frac
            # The policy action is weight=cap*fraction, so include the
            # change-of-variables Jacobian in the recorded action density.
            logp = logp + gate_dist.log_prob(gate) + gate * (frac_dist.log_prob(frac) - torch.log(cap))
            remaining = torch.clamp(remaining-weight, min=0.0)
            if industry_remaining is not None:
                same_industry = industry_ids == industry_ids[i]
                sector = torch.where(same_industry, torch.clamp(sector - weight, min=0.0), sector)
        return LowSample(weights, logp, active, permutation, remaining_trace, alphas, betas, gate_logits_saved, gates,
                         caps, fractions, eligible_mask.bool())

    def value_high(self, state: torch.Tensor) -> torch.Tensor:
        return self.high_critic(state).squeeze(-1)

    def value_low(self, state: torch.Tensor, candidate_features: torch.Tensor,
                  high_action_embedding: torch.Tensor) -> torch.Tensor:
        base = state.expand(candidate_features.shape[0], -1)
        high = high_action_embedding.expand(candidate_features.shape[0], -1)
        return self.low_critic(torch.cat((base, candidate_features, high), -1)).squeeze(-1)

    @staticmethod
    def low_log_prob(sample: LowSample, gate_logits: torch.Tensor,
                     alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        """Recompute saved factor log-probabilities for PPO ratio checks."""
        terms = HierarchicalPolicy.low_log_prob_terms(sample, gate_logits, alpha, beta)
        return terms.sum()

    @staticmethod
    def low_log_prob_terms(sample: LowSample, gate_logits: torch.Tensor,
                           alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        """Return one saved action-density term per candidate.

        Inactive or masked candidates contribute exactly zero.  Keeping the
        vector (instead of only its sum) makes the PPO ratio auditable and
        permits factor-level clipping without reconstructing the rollout.
        """
        if gate_logits.shape != sample.gates.shape or alpha.shape != sample.gates.shape or beta.shape != sample.gates.shape:
            raise ValueError("saved low-policy factors must have matching shapes")
        valid = sample.eligible_mask & (sample.caps > 0)
        gate_dist = Bernoulli(logits=gate_logits)
        frac = sample.fractions.clamp(1e-6, 1 - 1e-6)
        frac_dist = Beta(alpha.clamp_min(1e-6), beta.clamp_min(1e-6))
        terms = gate_dist.log_prob(sample.gates) + sample.gates * (
            frac_dist.log_prob(frac) - torch.log(sample.caps.clamp_min(1e-12)))
        return torch.where(valid, terms, torch.zeros_like(terms))

    def evaluate_low_action(self, state: torch.Tensor, candidate_features: torch.Tensor,
                            sample: LowSample) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Re-evaluate a saved autoregressive action under the current policy.

        Returns per-candidate log-probability terms, entropy terms, and a mask
        identifying factors that actually participated in the rollout.
        The saved permutation, gates, fractions, remaining exposure and caps
        define the exact behavior action and its conditional path.
        """
        n = candidate_features.shape[0]
        if state.ndim != 1 or candidate_features.ndim != 2 or candidate_features.shape[0] != n:
            raise ValueError("evaluate_low_action expects one state and [N,F] candidates")
        tensors = (sample.weights, sample.gates, sample.fractions, sample.caps,
                   sample.remaining_exposure, sample.eligible_mask, sample.permutation)
        if any(t.shape != (n,) for t in tensors):
            raise ValueError("saved low action context must align with candidates")
        device, dtype = state.device, state.dtype
        terms = torch.zeros(n, device=device, dtype=dtype)
        entropy = torch.zeros_like(terms)
        valid = sample.eligible_mask.to(device).bool() & (sample.caps.to(device) > 0)
        hidden = torch.tanh(self.low_init(state))
        for idx_t in sample.permutation.to(device):
            i = int(idx_t.item())
            if not bool(valid[i]):
                continue
            remaining = sample.remaining_exposure[i].to(device=device, dtype=dtype)
            cap = sample.caps[i].to(device=device, dtype=dtype)
            inputs = torch.cat((state, candidate_features[i], remaining.view(1), cap.view(1))).unsqueeze(0)
            hidden = self.low_cell(inputs, hidden.unsqueeze(0)).squeeze(0)
            gate_dist = Bernoulli(logits=self.low_gate(hidden).squeeze(-1))
            alpha = torch.nn.functional.softplus(self.low_alpha(hidden).squeeze(-1)) + 1.0
            beta = torch.nn.functional.softplus(self.low_beta(hidden).squeeze(-1)) + 1.0
            frac_dist = Beta(alpha, beta)
            gate = sample.gates[i].to(device=device, dtype=dtype)
            frac = sample.fractions[i].to(device=device, dtype=dtype).clamp(1e-6, 1 - 1e-6)
            terms[i] = gate_dist.log_prob(gate) + gate * (frac_dist.log_prob(frac) - torch.log(cap))
            entropy[i] = gate_dist.entropy() + gate * frac_dist.entropy()
        return terms, entropy, valid
