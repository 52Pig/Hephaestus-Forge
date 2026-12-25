import pytest

torch = pytest.importorskip("torch")

from src.position_manage.models.hierarchical_rl.centralized_critic import HighActionSetCritic, LowFactorCritic
from src.training.centralized_critic_trainer import CentralizedCriticTrainer


def _trainer():
    return CentralizedCriticTrainer(
        HighActionSetCritic(global_dim=4, candidate_dim=3, hidden_dim=12),
        LowFactorCritic(global_dim=4, candidate_dim=3, prefix_dim=2,
                        hidden_dim=12),
        calibration_bins=3,
    )


def test_high_critic_training_reports_calibration_and_only_observed_cf_labels():
    torch.manual_seed(71)
    trainer = _trainer()
    batch, count = 2, 5
    global_state = torch.randn(batch, 4)
    candidates = torch.randn(batch, count, 3)
    actions = torch.randint(0, 3, (batch, count))
    target = torch.tensor([.01, -.02])
    valid = torch.ones(batch, count, 3, dtype=torch.bool)
    cf_targets = torch.zeros(batch, count, 3)
    cf_mask = torch.zeros_like(valid)
    cf_mask.scatter_(-1, actions.unsqueeze(-1), True)
    cf_targets.scatter_(-1, actions.unsqueeze(-1), target[:, None, None].expand(-1, count, 1))

    result = trainer.update_high(
        global_state=global_state,
        candidate_features=candidates,
        actions=actions,
        option_target=target,
        valid_actions=valid,
        counterfactual_targets=cf_targets,
        counterfactual_target_mask=cf_mask,
        chunk_size=4,
    ).metrics

    assert result["counterfactual_supervised_count"] == batch * count
    assert result["factual_q_calibration"]["count"] == batch
    assert result["value_calibration"]["count"] == batch
    assert len(result["factual_q_calibration"]["bins"]) == 2
    assert result["factual_q_td_error_variance"] >= 0


def test_high_counterfactual_targets_require_explicit_valid_masks():
    trainer = _trainer()
    with pytest.raises(ValueError, match="explicit target and legal-action masks"):
        trainer.update_high(
            global_state=torch.zeros(1, 4),
            candidate_features=torch.zeros(1, 2, 3),
            actions=torch.zeros(1, 2, dtype=torch.long),
            option_target=torch.zeros(1),
            counterfactual_targets=torch.zeros(1, 2, 3),
        )


def test_low_critic_training_and_factor_advantage_masks():
    torch.manual_seed(73)
    trainer = _trainer()
    batch, count = 2, 4
    global_state = torch.randn(batch, 4)
    candidates = torch.randn(batch, count, 3)
    high_actions = torch.randint(0, 3, (batch, count))
    prefix = torch.randn(batch, count, 2)
    low_actions = torch.rand(batch, count, 2)
    mask = torch.tensor([[1, 1, 1, 0], [1, 0, 1, 1]], dtype=torch.bool)
    target = torch.randn(batch, count) * .01

    result = trainer.update_low(
        global_state=global_state,
        candidate_features=candidates,
        high_actions=high_actions,
        prefix_features=prefix,
        low_action_features=low_actions,
        daily_target=target,
        factor_mask=mask,
    ).metrics
    advantages = trainer.low_factor_advantages(
        global_state=global_state,
        candidate_features=candidates,
        high_actions=high_actions,
        prefix_features=prefix,
        low_action_features=low_actions,
        factor_mask=mask,
    )

    assert result["active_factor_count"] == int(mask.sum())
    assert result["q_calibration"]["count"] == int(mask.sum())
    assert result["td_error_variance"] >= 0
    assert torch.equal(advantages[~mask], torch.zeros_like(advantages[~mask]))
    assert not advantages.requires_grad


def test_empty_low_factor_batch_is_rejected():
    trainer = _trainer()
    with pytest.raises(ValueError, match="active daily targets"):
        trainer.update_low(
            global_state=torch.zeros(1, 4),
            candidate_features=torch.zeros(1, 2, 3),
            high_actions=torch.zeros(1, 2, dtype=torch.long),
            prefix_features=torch.zeros(1, 2, 2),
            low_action_features=torch.zeros(1, 2, 2),
            daily_target=torch.zeros(1, 2),
            factor_mask=torch.zeros(1, 2, dtype=torch.bool),
        )
