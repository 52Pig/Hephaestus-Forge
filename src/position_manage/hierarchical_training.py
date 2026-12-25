"""Coordinate centralized-critic fitting and hierarchical PPO updates.

The coordinator consumes tensors materialized from immutable rollout records.
It deliberately does not load market data or construct environment targets:
those steps must pass the Stage 0 point-in-time and execution audits first.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence

import torch

from src.position_manage.centralized_critic_trainer import CentralizedCriticTrainer, CriticTrainResult
from src.position_manage.hierarchical_batch import (BatchUpdateResult, EvaluatedAction,
                                         Evaluator, HierarchicalBatchRunner)
from src.position_manage.hierarchical_rollout import HierarchicalRollout


@dataclass(frozen=True)
class CentralizedCriticBatch:
    """Replay-derived centralized critic inputs, aligned by decision ID.

    High rows are option origins only. Low rows contain every daily transition.
    ``low_daily_targets`` are factor-conditioned daily return targets generated
    from the ledger/critic bootstrap; they are not per-stock realized returns.
    """

    high_decision_ids: Sequence[str]
    high_global_state: torch.Tensor
    high_candidate_features: torch.Tensor
    high_actions: torch.Tensor
    high_action_probabilities: torch.Tensor
    high_option_targets: torch.Tensor
    high_candidate_mask: torch.Tensor
    high_valid_actions: torch.Tensor
    low_decision_ids: Sequence[str]
    low_global_state: torch.Tensor
    low_candidate_features: torch.Tensor
    low_high_actions: torch.Tensor
    low_prefix_features: torch.Tensor
    low_action_features: torch.Tensor
    low_daily_targets: torch.Tensor
    low_factor_mask: torch.Tensor

    def validate_against(self, rollout: HierarchicalRollout) -> None:
        transitions = rollout.transitions
        expected_low = [t.decision_id for t in transitions]
        expected_high = [t.decision_id for t in transitions if t.option_step == 1]
        if list(self.low_decision_ids) != expected_low:
            raise ValueError("low critic rows must match rollout decisions in exact order")
        if list(self.high_decision_ids) != expected_high:
            raise ValueError("high critic rows must match option-origin decisions in exact order")
        high_batch = len(expected_high)
        low_batch = len(expected_low)
        if self.high_global_state.ndim != 2 or self.high_global_state.shape[0] != high_batch:
            raise ValueError("high_global_state must have one row per option origin")
        if self.high_candidate_features.ndim != 3 or self.high_candidate_features.shape[0] != high_batch:
            raise ValueError("high_candidate_features must have shape [option_origins,N,F]")
        high_n = self.high_candidate_features.shape[1]
        if high_n <= 0 or self.high_candidate_features.shape[2] <= 0:
            raise ValueError("high candidate and feature dimensions must be non-empty")
        if self.high_actions.shape != (high_batch, high_n):
            raise ValueError("high_actions must align to high candidate rows")
        if self.high_action_probabilities.ndim != 3 or self.high_action_probabilities.shape[:2] != (high_batch, high_n):
            raise ValueError("high_action_probabilities must have shape [option_origins,N,A]")
        action_count = self.high_action_probabilities.shape[-1]
        if self.high_valid_actions.shape != (high_batch, high_n, action_count):
            raise ValueError("high_valid_actions must align with action probabilities")
        if self.high_candidate_mask.shape != (high_batch, high_n):
            raise ValueError("high_candidate_mask must align to high candidates")
        if self.high_option_targets.shape != (high_batch,):
            raise ValueError("high_option_targets must have one option-scale target per origin")
        if high_batch and not torch.isfinite(self.high_option_targets).all():
            raise ValueError("high_option_targets must be finite")
        if high_batch:
            if not torch.isfinite(self.high_action_probabilities).all() or (self.high_action_probabilities < 0).any():
                raise ValueError("high action probabilities must be finite and non-negative")
            if self.high_actions.dtype.is_floating_point and not torch.equal(
                    self.high_actions, self.high_actions.round()):
                raise ValueError("high actions must contain integer action indices")
            legal = self.high_valid_actions.bool()
            active = self.high_candidate_mask.bool()
            if (active & ~legal.any(dim=-1)).any():
                raise ValueError("each active high candidate needs at least one legal action")
            if ((self.high_actions < 0) | (self.high_actions >= action_count)).any():
                raise ValueError("high action index is outside the action set")
            chosen_legal = legal.gather(-1, self.high_actions.long().unsqueeze(-1)).squeeze(-1)
            if (active & ~chosen_legal).any():
                raise ValueError("sampled high action is illegal for its candidate")
            if (self.high_action_probabilities.masked_select(~legal).abs() > 1e-6).any():
                raise ValueError("illegal high actions must have zero probability")
            probability_sums = self.high_action_probabilities.sum(dim=-1)
            if not torch.allclose(probability_sums[active], torch.ones_like(probability_sums[active]),
                                  atol=1e-4, rtol=1e-4):
                raise ValueError("legal high action probabilities must sum to one")
            if (self.high_action_probabilities.masked_select(~active.unsqueeze(-1).expand_as(
                    self.high_action_probabilities)).abs() > 1e-6).any():
                raise ValueError("masked high candidates must have zero action probability")
        if self.low_global_state.ndim != 2 or self.low_global_state.shape[0] != low_batch:
            raise ValueError("low_global_state must have one row per daily transition")
        if self.low_candidate_features.ndim != 3 or self.low_candidate_features.shape[0] != low_batch:
            raise ValueError("low_candidate_features must have shape [days,N,F]")
        low_n = self.low_candidate_features.shape[1]
        if low_n <= 0 or self.low_candidate_features.shape[2] <= 0:
            raise ValueError("low candidate and feature dimensions must be non-empty")
        if self.low_high_actions.shape != (low_batch, low_n):
            raise ValueError("low_high_actions must align to low candidate rows")
        if self.low_prefix_features.ndim != 3 or self.low_prefix_features.shape[:2] != (low_batch, low_n):
            raise ValueError("low_prefix_features must have shape [days,N,P]")
        if self.low_action_features.shape != (low_batch, low_n, 2):
            raise ValueError("low_action_features must have shape [days,N,2]")
        if self.low_daily_targets.shape != (low_batch, low_n):
            raise ValueError("low_daily_targets must have shape [days,N]")
        if self.low_factor_mask.shape != (low_batch, low_n):
            raise ValueError("low_factor_mask must have shape [days,N]")
        if low_batch:
            if self.low_high_actions.dtype.is_floating_point and not torch.equal(
                    self.low_high_actions, self.low_high_actions.round()):
                raise ValueError("low high-level actions must contain integer action indices")
            if ((self.low_high_actions < 0) | (self.low_high_actions > 2)).any():
                raise ValueError("low high-level action index must be in the configured 0..2 set")
            active = self.low_factor_mask.bool()
            action_features = self.low_action_features
            if active.any():
                selected_features = action_features[active]
                if not torch.isfinite(selected_features).all():
                    raise ValueError("active low action features must be finite")
                if ((selected_features < 0) | (selected_features > 1)).any():
                    raise ValueError("low gate and Beta fraction features must be in [0,1]")
                if not torch.isfinite(self.low_daily_targets[active]).all():
                    raise ValueError("active low daily targets must be finite")


def _tensor_from_metadata(value: Any, *, name: str) -> torch.Tensor:
    """Convert a recorded critic input without manufacturing missing labels."""
    if isinstance(value, torch.Tensor):
        out = value.detach().clone()
    else:
        try:
            out = torch.as_tensor(value)
        except Exception as exc:  # pragma: no cover - defensive error context
            raise ValueError(f"critic input {name} is not tensor-like") from exc
    if not out.is_floating_point():
        # Integer actions and boolean masks are valid. The finite check below
        # applies only to floating tensors.
        return out
    if not torch.isfinite(out).all():
        raise ValueError(f"critic input {name} contains NaN or Inf")
    return out


def _stack_recorded(records: Sequence[Mapping[str, Any]], key: str) -> torch.Tensor:
    values = [_tensor_from_metadata(r[key], name=key) for r in records]
    if not values:
        raise ValueError(f"cannot materialize empty critic field: {key}")
    shapes = {tuple(v.shape) for v in values}
    if len(shapes) != 1:
        raise ValueError(f"critic input {key} has inconsistent per-row shapes")
    return torch.stack(values, dim=0)


def materialize_critic_batch(rollout: HierarchicalRollout) -> CentralizedCriticBatch:
    """Build a critic batch from immutable rollout metadata.

    Producers must put a ``critic_inputs`` mapping on every transition.  The
    function intentionally refuses to infer features or targets from rewards:
    this keeps point-in-time feature construction and ledger target generation
    outside the training layer, where they can be audited independently.
    """
    if not rollout.transitions:
        raise ValueError("cannot materialize an empty rollout")
    low_records = []
    high_records = []
    for transition in rollout.transitions:
        payload = transition.metadata.get("critic_inputs")
        if not isinstance(payload, Mapping):
            raise ValueError(f"missing critic_inputs for {transition.decision_id}")
        low_records.append(payload)
        if transition.option_step == 1:
            high_records.append(payload)

    low_keys = ("low_global_state", "low_candidate_features", "low_high_actions",
                "low_prefix_features", "low_action_features", "low_daily_targets",
                "low_factor_mask")
    high_keys = ("high_global_state", "high_candidate_features", "high_actions",
                 "high_action_probabilities", "high_option_targets",
                 "high_candidate_mask", "high_valid_actions")
    for payload in low_records:
        missing = [key for key in low_keys if key not in payload]
        if missing:
            raise ValueError(f"missing low critic inputs: {', '.join(missing)}")
    for payload in high_records:
        missing = [key for key in high_keys if key not in payload]
        if missing:
            raise ValueError(f"missing high critic inputs: {', '.join(missing)}")
    if not high_records:
        raise ValueError("rollout contains no option-origin critic inputs")

    batch = CentralizedCriticBatch(
        high_decision_ids=[t.decision_id for t in rollout.transitions if t.option_step == 1],
        high_global_state=_stack_recorded(high_records, "high_global_state"),
        high_candidate_features=_stack_recorded(high_records, "high_candidate_features"),
        high_actions=_stack_recorded(high_records, "high_actions").long(),
        high_action_probabilities=_stack_recorded(high_records, "high_action_probabilities"),
        high_option_targets=_stack_recorded(high_records, "high_option_targets").reshape(-1),
        high_candidate_mask=_stack_recorded(high_records, "high_candidate_mask").bool(),
        high_valid_actions=_stack_recorded(high_records, "high_valid_actions").bool(),
        low_decision_ids=[t.decision_id for t in rollout.transitions],
        low_global_state=_stack_recorded(low_records, "low_global_state"),
        low_candidate_features=_stack_recorded(low_records, "low_candidate_features"),
        low_high_actions=_stack_recorded(low_records, "low_high_actions").long(),
        low_prefix_features=_stack_recorded(low_records, "low_prefix_features"),
        low_action_features=_stack_recorded(low_records, "low_action_features"),
        low_daily_targets=_stack_recorded(low_records, "low_daily_targets"),
        low_factor_mask=_stack_recorded(low_records, "low_factor_mask").bool(),
    )
    batch.validate_against(rollout)
    return batch


@dataclass
class HierarchicalTrainingResult:
    actor: BatchUpdateResult
    high_critic: CriticTrainResult
    low_critic: CriticTrainResult

    def metrics(self) -> Dict[str, Dict[str, object]]:
        return {"actor_low": self.actor.low, "actor_high": self.actor.high,
                "critic_high": self.high_critic.metrics,
                "critic_low": self.low_critic.metrics}


class HierarchicalTrainingCoordinator:
    """Fit critics and run PPO while keeping all rows tied to their decisions.

    Counterfactual/factor advantages are evaluated with the pre-update critics,
    then those critics are fitted on the same factual batch, and finally PPO
    replays the saved actions under the current actors. This ordering avoids
    silently using newly fitted in-sample critic outputs as actor advantages.
    """

    def __init__(self, batch_runner: HierarchicalBatchRunner,
                 critics: CentralizedCriticTrainer, *, counterfactual_chunk_size: int = 4096):
        if counterfactual_chunk_size <= 0:
            raise ValueError("counterfactual_chunk_size must be positive")
        self.batch_runner = batch_runner
        self.critics = critics
        self.counterfactual_chunk_size = counterfactual_chunk_size

    @staticmethod
    def _gather_factual_high_advantage(all_action_advantages: torch.Tensor,
                                       actions: torch.Tensor) -> torch.Tensor:
        # ``HighActionSetCritic.counterfactual_advantages`` already returns
        # the factual-vs-policy baseline contrast for each candidate, shape
        # [B,N].  The action tensor is still checked here to catch accidental
        # row/candidate reordering before the value reaches PPO.
        if all_action_advantages.ndim != 2 or actions.shape != all_action_advantages.shape:
            raise ValueError("counterfactual advantages/actions do not align")
        return all_action_advantages

    def update(self, rollout: HierarchicalRollout, batch: CentralizedCriticBatch, *,
               low_evaluator: Evaluator, high_evaluator: Evaluator,
               low_last_value: float | None = None,
               high_last_value: float | None = None) -> HierarchicalTrainingResult:
        if not rollout.transitions:
            raise ValueError("cannot train on an empty rollout")
        batch.validate_against(rollout)

        # These estimates are detached by the critic helper and correspond to
        # exactly the sampled direction/allocation actions in the records.
        high_all_advantages = self.critics.high_counterfactual_advantages(
            global_state=batch.high_global_state,
            candidate_features=batch.high_candidate_features,
            actions=batch.high_actions,
            action_probabilities=batch.high_action_probabilities,
            candidate_mask=batch.high_candidate_mask,
            valid_actions=batch.high_valid_actions,
            chunk_size=self.counterfactual_chunk_size)
        high_factor_advantages = self._gather_factual_high_advantage(
            high_all_advantages, batch.high_actions)
        low_factor_advantages = self.critics.low_factor_advantages(
            global_state=batch.low_global_state,
            candidate_features=batch.low_candidate_features,
            high_actions=batch.low_high_actions,
            prefix_features=batch.low_prefix_features,
            low_action_features=batch.low_action_features,
            factor_mask=batch.low_factor_mask)

        high_critic_result = self.critics.update_high(
            global_state=batch.high_global_state,
            candidate_features=batch.high_candidate_features,
            actions=batch.high_actions,
            option_target=batch.high_option_targets,
            candidate_mask=batch.high_candidate_mask,
            valid_actions=batch.high_valid_actions,
            chunk_size=self.counterfactual_chunk_size)
        low_critic_result = self.critics.update_low(
            global_state=batch.low_global_state,
            candidate_features=batch.low_candidate_features,
            high_actions=batch.low_high_actions,
            prefix_features=batch.low_prefix_features,
            low_action_features=batch.low_action_features,
            daily_target=batch.low_daily_targets,
            factor_mask=batch.low_factor_mask)

        low_advantage_by_id = {
            decision_id: low_factor_advantages[i:i + 1]
            for i, decision_id in enumerate(batch.low_decision_ids)
        }
        high_advantage_by_id = {
            decision_id: high_factor_advantages[i:i + 1]
            for i, decision_id in enumerate(batch.high_decision_ids)
        }

        def with_factor_advantage(evaluator: Evaluator,
                                  values: Dict[str, torch.Tensor], name: str) -> Evaluator:
            def evaluate(transition, advantage):
                result = evaluator(transition, advantage)
                if transition.decision_id not in values:
                    raise ValueError(f"missing {name} critic advantage: {transition.decision_id}")
                factor_adv = values[transition.decision_id].to(
                    device=result.new_log_prob_terms.device,
                    dtype=result.new_log_prob_terms.dtype)
                if factor_adv.shape != result.new_log_prob_terms.shape:
                    raise ValueError(f"{name} critic factor count differs from replayed policy action")
                return EvaluatedAction(
                    new_log_prob_terms=result.new_log_prob_terms,
                    old_log_prob_terms=result.old_log_prob_terms,
                    value=result.value,
                    entropy_terms=result.entropy_terms,
                    factor_mask=result.factor_mask,
                    factor_advantages=factor_adv)
            return evaluate

        actor_result = self.batch_runner.update(
            rollout,
            low_evaluator=with_factor_advantage(low_evaluator, low_advantage_by_id, "low"),
            high_evaluator=with_factor_advantage(high_evaluator, high_advantage_by_id, "high"),
            low_last_value=low_last_value,
            high_last_value=high_last_value)
        return HierarchicalTrainingResult(actor_result, high_critic_result, low_critic_result)
