"""Auditable rollout-to-PPO batching for the hierarchical policy.

The module deliberately keeps model-specific replay outside the batch builder.
Callers provide evaluators that replay a saved action under the current policy.
This makes the probability/reward alignment explicit and testable without
coupling the trainer to a particular feature tensor layout.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Mapping, Sequence

import numpy as np
import torch

from src.position_manage.hierarchical_ppo import HierarchicalPPO
from src.position_manage.hierarchical_rollout import DailyTransition, HierarchicalRollout


@dataclass(frozen=True)
class EvaluatedAction:
    """Current-policy replay result for one saved action."""

    new_log_prob_terms: torch.Tensor
    old_log_prob_terms: torch.Tensor
    value: torch.Tensor
    entropy_terms: torch.Tensor | None = None
    factor_mask: torch.Tensor | None = None
    factor_advantages: torch.Tensor | None = None


@dataclass(frozen=True)
class BatchUpdateResult:
    low: Dict[str, float]
    high: Dict[str, float]
    low_advantages: np.ndarray
    high_advantages: np.ndarray


Evaluator = Callable[[DailyTransition, float], EvaluatedAction]


def _check_rollout(transitions: Sequence[DailyTransition]) -> None:
    if not transitions:
        raise ValueError("cannot update PPO with an empty rollout")
    dates = [t.trade_date for t in transitions]
    if dates != sorted(dates):
        raise ValueError("rollout transitions must be chronological")
    versions = {t.policy_version for t in transitions}
    if len(versions) != 1 or not next(iter(versions)):
        raise ValueError("a PPO batch cannot mix policy versions")
    decision_ids = [t.decision_id for t in transitions]
    if any(not value for value in decision_ids) or len(set(decision_ids)) != len(decision_ids):
        raise ValueError("rollout decision ids must be present and unique")
    option_indices: dict[str, list[int]] = {}
    for t in transitions:
        if not np.isfinite(t.reward):
            raise ValueError("rollout contains a non-finite reward")
        if t.low_log_prob is None:
            raise ValueError(f"low-level behavior log-probability is missing: {t.decision_id}")
        if t.low_value is None or t.high_value is None:
            raise ValueError(f"saved critic values are required: {t.decision_id}")
        if not np.isfinite(t.low_value) or not np.isfinite(t.high_value):
            raise ValueError(f"saved critic values must be finite: {t.decision_id}")
    for i, t in enumerate(transitions):
        option_id = t.option_id or t.decision_id
        option_indices.setdefault(option_id, []).append(i)
        if t.option_step == 1 and t.high_log_prob is None:
            raise ValueError(f"high-level origin log-probability is missing: {t.decision_id}")
        if t.option_step > 1 and t.high_log_prob is not None:
            raise ValueError("high-level behavior log-probability belongs only to option origins")
    for indices in option_indices.values():
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError("an option id cannot reappear after another option starts")
        option = [transitions[i] for i in indices]
        if option[0].option_step != 1 or any(t.option_step != j + 1 for j, t in enumerate(option)):
            raise ValueError("each option must have contiguous steps starting at one")
        if len({t.option_duration for t in option}) != 1:
            raise ValueError("option duration differs within an option")


class HierarchicalBatchRunner:
    """Construct and update auditable high/low PPO batches.

    ``low_evaluator`` and ``high_evaluator`` must replay the saved behavior
    action and return current-policy log-probability terms.  The old terms are
    checked against the recorded action probability, so a malformed record
    cannot silently train the wrong action.
    """

    def __init__(self, ppo: HierarchicalPPO):
        self.ppo = ppo

    @staticmethod
    def _validate_evaluation(result: EvaluatedAction, *, name: str) -> None:
        new = result.new_log_prob_terms
        old = result.old_log_prob_terms
        if new.ndim != 2 or old.shape != new.shape:
            raise ValueError(f"{name} log-probability terms must be [batch, factors]")
        if result.value.ndim != 1 or result.value.shape[0] != new.shape[0]:
            raise ValueError(f"{name} value must have one value per transition")
        if new.shape[0] != 1:
            raise ValueError(f"{name} evaluator must return exactly one transition")
        if result.factor_mask is not None and result.factor_mask.shape != new.shape:
            raise ValueError(f"{name} factor_mask must match log-probability terms")
        if result.entropy_terms is not None and result.entropy_terms.shape != new.shape:
            raise ValueError(f"{name} entropy_terms must match log-probability terms")
        if result.factor_advantages is not None and result.factor_advantages.shape != new.shape:
            raise ValueError(f"{name} factor_advantages must match log-probability terms")
        mask = (torch.ones_like(new, dtype=torch.bool) if result.factor_mask is None
                else result.factor_mask.bool())
        if (mask & (~torch.isfinite(new) | ~torch.isfinite(old))).any():
            raise ValueError(f"{name} active action factors must have finite log-probabilities")
        if result.factor_advantages is not None and (
                mask & ~torch.isfinite(result.factor_advantages)).any():
            raise ValueError(f"{name} active factor advantages must be finite")

    def update(self, rollout: HierarchicalRollout, *,
               low_evaluator: Evaluator, high_evaluator: Evaluator,
               low_last_value: float | None = None,
               high_last_value: float | None = None) -> BatchUpdateResult:
        transitions = rollout.transitions
        _check_rollout(transitions)
        saved_low = np.asarray([t.low_value if t.low_value is not None else 0.0 for t in transitions], dtype=float)
        saved_high = np.asarray([t.high_value if t.high_value is not None else 0.0 for t in transitions], dtype=float)
        low_adv, high_adv = rollout.advantages(saved_high, saved_low, low_last_value,
                                               high_last_value)
        low_adv_t = torch.as_tensor(low_adv, dtype=torch.float32)
        high_adv_t = torch.as_tensor(high_adv, dtype=torch.float32)

        low_results = [low_evaluator(t, float(a)) for t, a in zip(transitions, low_adv)]
        high_indices = [i for i, t in enumerate(transitions)
                        if t.option_step == 1]
        if not high_indices:
            raise ValueError("rollout contains no option-origin high-level actions")
        for result in low_results:
            self._validate_evaluation(result, name="low")

        def check_old(results: Sequence[EvaluatedAction], source: Sequence[DailyTransition],
                      field: str) -> None:
            for result, transition in zip(results, source):
                mask = result.factor_mask
                terms = result.old_log_prob_terms
                if mask is not None:
                    terms = torch.where(mask.bool(), terms, torch.zeros_like(terms))
                recorded = getattr(transition, field)
                if recorded is None:
                    raise ValueError(f"saved {field} is missing: {transition.decision_id}")
                expected = float(torch.as_tensor(recorded, dtype=terms.dtype).sum())
                actual = float(terms.sum().detach())
                if not np.isfinite(expected) or abs(actual - expected) > 1e-4:
                    raise ValueError(f"saved {field} does not match replayed action probability")

        check_old(low_results, transitions, "low_log_prob")

        def stack(results: Iterable[EvaluatedAction], field: str) -> torch.Tensor | None:
            values = [getattr(r, field) for r in results]
            if values[0] is None:
                return None
            return torch.cat(values, dim=0)

        low_new = torch.cat([r.new_log_prob_terms for r in low_results], dim=0)
        low_old = torch.cat([r.old_log_prob_terms for r in low_results], dim=0)
        low_val = torch.cat([r.value for r in low_results], dim=0)
        low_target = torch.as_tensor(saved_low + low_adv, dtype=low_val.dtype, device=low_val.device)
        low_entropy = stack(low_results, "entropy_terms")
        low_mask = stack(low_results, "factor_mask")
        # Advantages are transition-level. Normalization is shared within each
        # temporal scale and never performed per action factor.
        if all(r.factor_advantages is None for r in low_results):
            low_policy_adv = HierarchicalPPO.normalize_advantage(low_adv_t)
        elif any(r.factor_advantages is None for r in low_results):
            raise ValueError("factor advantages must be supplied for every low-level transition")
        else:
            low_raw_factor_adv = torch.cat([r.factor_advantages for r in low_results], dim=0)
            low_factor_mask = (torch.ones_like(low_raw_factor_adv, dtype=torch.bool)
                               if low_mask is None else low_mask.bool())
            low_policy_adv = HierarchicalPPO.normalize_factor_advantage(
                low_raw_factor_adv, low_factor_mask)
        low_metrics = self.ppo.update_factorized(
            low_new, low_old, low_policy_adv, low_val, low_target, low_entropy, low_mask)

        # Re-evaluate after the low update because the policy may share an
        # encoder/optimizer. This avoids using an autograd graph whose weights
        # have already been mutated by the low-level update.
        high_sources = [transitions[i] for i in high_indices]
        high_results = [high_evaluator(t, float(high_adv[i]))
                        for i, t in zip(high_indices, high_sources)]
        for result in high_results:
            self._validate_evaluation(result, name="high")
        check_old(high_results, high_sources, "high_log_prob")
        high_new = torch.cat([r.new_log_prob_terms for r in high_results], dim=0)
        high_old = torch.cat([r.old_log_prob_terms for r in high_results], dim=0)
        high_val = torch.cat([r.value for r in high_results], dim=0)
        high_target = torch.as_tensor(saved_high[high_indices] + high_adv[high_indices],
                                      dtype=high_val.dtype, device=high_val.device)
        high_entropy = stack(high_results, "entropy_terms")
        high_mask = stack(high_results, "factor_mask")
        if all(r.factor_advantages is None for r in high_results):
            high_policy_adv = HierarchicalPPO.normalize_advantage(
                high_adv_t[torch.as_tensor(high_indices)])
        elif any(r.factor_advantages is None for r in high_results):
            raise ValueError("factor advantages must be supplied for every high-level origin")
        else:
            high_raw_factor_adv = torch.cat([r.factor_advantages for r in high_results], dim=0)
            high_factor_mask = (torch.ones_like(high_raw_factor_adv, dtype=torch.bool)
                                if high_mask is None else high_mask.bool())
            high_policy_adv = HierarchicalPPO.normalize_factor_advantage(
                high_raw_factor_adv, high_factor_mask)
        high_metrics = self.ppo.update_factorized(
            high_new, high_old, high_policy_adv, high_val, high_target,
            high_entropy, high_mask)
        return BatchUpdateResult(low_metrics, high_metrics, low_adv, high_adv)

