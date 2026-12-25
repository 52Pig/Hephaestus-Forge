from dataclasses import replace

import pytest
import torch

from src.position_manage.centralized_critic import HighActionSetCritic, LowFactorCritic
from src.position_manage.centralized_critic_trainer import CentralizedCriticTrainer
from src.position_manage.hierarchical_batch import EvaluatedAction, HierarchicalBatchRunner
from src.position_manage.hierarchical_ppo import HierarchicalPPO
from src.position_manage.hierarchical_rollout import DailyTransition, HierarchicalRollout
from src.position_manage.hierarchical_training import (CentralizedCriticBatch,
                                             HierarchicalTrainingCoordinator,
                                             materialize_critic_batch)


def test_coordinator_keeps_rows_aligned_and_updates_both_scales():
    torch.manual_seed(3)
    rollout = HierarchicalRollout(13)
    rollout.add(DailyTransition("d1", "2026-01-01", [], 0, 0.0, [], 0.0,
                                0.01, [], option_id="o1", option_step=1,
                                option_duration=2, high_value=0.0, low_value=0.0,
                                policy_version="p"))
    rollout.add(DailyTransition("d2", "2026-01-02", [], 1, None, [], 0.0,
                                -0.01, [], option_id="o1", option_step=2,
                                option_duration=2, terminated=True,
                                high_value=0.0, low_value=0.0, policy_version="p"))
    high = HighActionSetCritic(3, 2, hidden_dim=8)
    low = LowFactorCritic(3, 2, prefix_dim=2, hidden_dim=8)
    critic_trainer = CentralizedCriticTrainer(high, low, lr=1e-3)
    policy = torch.nn.Linear(1, 1, bias=False)
    ppo = HierarchicalPPO(policy, lr=1e-3)
    coordinator = HierarchicalTrainingCoordinator(HierarchicalBatchRunner(ppo), critic_trainer)

    batch = CentralizedCriticBatch(
        high_decision_ids=["d1"],
        high_global_state=torch.randn(1, 3),
        high_candidate_features=torch.randn(1, 2, 2),
        high_actions=torch.tensor([[0, 1]]),
        high_action_probabilities=torch.full((1, 2, 3), 1 / 3),
        high_option_targets=torch.tensor([0.01]),
        high_candidate_mask=torch.ones(1, 2, dtype=torch.bool),
        high_valid_actions=torch.ones(1, 2, 3, dtype=torch.bool),
        low_decision_ids=["d1", "d2"],
        low_global_state=torch.randn(2, 3),
        low_candidate_features=torch.randn(2, 2, 2),
        low_high_actions=torch.zeros(2, 2, dtype=torch.long),
        low_prefix_features=torch.randn(2, 2, 2),
        low_action_features=torch.tensor([[[0.0, 0.25], [1.0, 0.75]],
                                          [[0.0, 0.5], [1.0, 0.5]]]),
        low_daily_targets=torch.tensor([[0.01, 0.01], [-0.01, -0.01]]),
        low_factor_mask=torch.ones(2, 2, dtype=torch.bool),
    )

    def evaluate(transition, advantage):
        terms = policy(torch.ones(1, 1)).expand(1, 2)
        return EvaluatedAction(terms, torch.zeros_like(terms),
                               policy(torch.ones(1, 1)).reshape(1),
                               entropy_terms=torch.zeros_like(terms),
                               factor_mask=torch.ones_like(terms, dtype=torch.bool))

    result = coordinator.update(rollout, batch, low_evaluator=evaluate,
                                high_evaluator=evaluate)
    assert result.actor.low["factor_count"] == 4
    assert result.actor.high["factor_count"] == 2
    assert result.low_critic.metrics["active_factor_count"] == 4


def test_coordinator_rejects_misaligned_decision_ids():
    rollout = HierarchicalRollout(1)
    rollout.add(DailyTransition("d1", "2026-01-01", [], 0, 0.0, [], 0.0,
                                0.0, [], terminated=True, high_value=0.0,
                                low_value=0.0, policy_version="p"))
    empty = torch.empty
    batch = CentralizedCriticBatch(
        high_decision_ids=[], high_global_state=empty((0, 1)),
        high_candidate_features=empty((0, 1, 1)), high_actions=torch.empty((0, 1), dtype=torch.long),
        high_action_probabilities=empty((0, 1, 3)), high_option_targets=empty((0,)),
        high_candidate_mask=torch.empty((0, 1), dtype=torch.bool),
        high_valid_actions=torch.empty((0, 1, 3), dtype=torch.bool),
        low_decision_ids=["wrong"], low_global_state=empty((1, 1)),
        low_candidate_features=empty((1, 1, 1)), low_high_actions=torch.zeros((1, 1), dtype=torch.long),
        low_prefix_features=empty((1, 1, 1)), low_action_features=empty((1, 1, 2)),
        low_daily_targets=empty((1, 1)), low_factor_mask=torch.ones((1, 1), dtype=torch.bool))
    with pytest.raises(ValueError, match="exact order"):
        batch.validate_against(rollout)


def test_materializer_requires_recorded_inputs_and_preserves_alignment():
    rollout = HierarchicalRollout(7)
    def inputs(offset):
        return {
            "low_global_state": [offset, 1.0],
            "low_candidate_features": [[offset, 0.0], [0.0, 1.0]],
            "low_high_actions": [0, 1],
            "low_prefix_features": [[0.0], [1.0]],
            "low_action_features": [[0.2, 0.3], [0.4, 0.5]],
            "low_daily_targets": [0.01, -0.01],
            "low_factor_mask": [True, False],
            "high_global_state": [offset, 2.0],
            "high_candidate_features": [[offset, 0.0], [0.0, 1.0]],
            "high_actions": [0, 1],
            "high_action_probabilities": [[0.6, 0.2, 0.2], [0.2, 0.6, 0.2]],
            "high_option_targets": 0.01,
            "high_candidate_mask": [True, True],
            "high_valid_actions": [[True, True, True], [True, True, True]],
        }
    rollout.add(DailyTransition("d1", "2026-01-01", [], 0, 0.0, [], 0.0,
                                0.01, [], option_id="o", option_step=1,
                                option_duration=2, metadata={"critic_inputs": inputs(1)}))
    rollout.add(DailyTransition("d2", "2026-01-02", [], 1, None, [], 0.0,
                                -0.01, [], option_id="o", option_step=2,
                                option_duration=2, terminated=True,
                                metadata={"critic_inputs": inputs(2)}))
    batch = materialize_critic_batch(rollout)
    assert batch.high_decision_ids == ["d1"]
    assert batch.low_decision_ids == ["d1", "d2"]
    assert batch.high_option_targets.shape == (1,)
    assert batch.low_factor_mask.shape == (2, 2)


def test_materializer_does_not_infer_missing_targets_from_rewards():
    rollout = HierarchicalRollout(1)
    rollout.add(DailyTransition("d1", "2026-01-01", [], 0, 0.0, [], 0.0,
                                0.01, [], terminated=True))
    with pytest.raises(ValueError, match="missing critic_inputs"):
        materialize_critic_batch(rollout)


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("high_action_probabilities", torch.tensor([[[float("nan"), 0.0, 1.0],
                                                       [0.2, 0.3, 0.5]]]), "finite and non-negative"),
        ("high_action_probabilities", torch.tensor([[[0.4, 0.4, 0.2],
                                                       [0.2, 0.3, 0.5]]]), "illegal high actions"),
        ("high_actions", torch.tensor([[0.5, 1.0]]), "integer action indices"),
        ("high_actions", torch.tensor([[0, 3]]), "outside the action set"),
        ("low_high_actions", torch.tensor([[0, 3]]), "configured 0..2 set"),
        ("low_action_features", torch.tensor([[[1.1, 0.2], [0.0, 0.0]]]), "must be in \\[0,1\\]"),
    ],
)
def test_critic_batch_rejects_invalid_actions_and_probabilities(field, replacement, message):
    rollout = HierarchicalRollout(1)
    rollout.add(DailyTransition("d1", "2026-01-01", [], 0, 0.0, [], 0.0,
                                0.0, [], terminated=True, high_value=0.0,
                                low_value=0.0, policy_version="p"))
    batch = CentralizedCriticBatch(
        high_decision_ids=["d1"],
        high_global_state=torch.zeros((1, 2)),
        high_candidate_features=torch.zeros((1, 2, 1)),
        high_actions=torch.tensor([[0, 1]]),
        high_action_probabilities=torch.tensor([[[0.5, 0.5, 0.0],
                                                  [0.2, 0.3, 0.5]]]),
        high_option_targets=torch.zeros(1),
        high_candidate_mask=torch.tensor([[True, True]]),
        high_valid_actions=torch.tensor([[[True, True, False],
                                           [True, True, True]]]),
        low_decision_ids=["d1"],
        low_global_state=torch.zeros((1, 2)),
        low_candidate_features=torch.zeros((1, 2, 1)),
        low_high_actions=torch.zeros((1, 2), dtype=torch.long),
        low_prefix_features=torch.zeros((1, 2, 1)),
        low_action_features=torch.tensor([[[0.0, 0.5], [0.0, 0.5]]]),
        low_daily_targets=torch.zeros((1, 2)),
        low_factor_mask=torch.ones((1, 2), dtype=torch.bool),
    )
    batch = replace(batch, **{field: replacement})
    with pytest.raises(ValueError, match=message):
        batch.validate_against(rollout)


def test_critic_batch_allows_zero_probability_for_masked_candidate():
    rollout = HierarchicalRollout(1)
    rollout.add(DailyTransition("d1", "2026-01-01", [], 0, 0.0, [], 0.0,
                                0.0, [], terminated=True, high_value=0.0,
                                low_value=0.0, policy_version="p"))
    batch = CentralizedCriticBatch(
        high_decision_ids=["d1"], high_global_state=torch.zeros((1, 2)),
        high_candidate_features=torch.zeros((1, 2, 1)), high_actions=torch.tensor([[0, 0]]),
        high_action_probabilities=torch.tensor([[[0.5, 0.5, 0.0], [0.0, 0.0, 0.0]]]),
        high_option_targets=torch.zeros(1), high_candidate_mask=torch.tensor([[True, False]]),
        high_valid_actions=torch.tensor([[[True, True, False], [False, False, False]]]),
        low_decision_ids=["d1"], low_global_state=torch.zeros((1, 2)),
        low_candidate_features=torch.zeros((1, 2, 1)), low_high_actions=torch.zeros((1, 2), dtype=torch.long),
        low_prefix_features=torch.zeros((1, 2, 1)),
        low_action_features=torch.tensor([[[0.0, 0.5], [0.0, 0.0]]]),
        low_daily_targets=torch.zeros((1, 2)), low_factor_mask=torch.tensor([[True, False]]))
    batch.validate_against(rollout)
