import pytest

torch = pytest.importorskip("torch")

from src.position_manage.models.hierarchical_rl.centralized_critic import HighActionSetCritic, LowFactorCritic


def test_high_counterfactual_critic_matches_replacement_forward_and_chunks():
    torch.manual_seed(41)
    critic = HighActionSetCritic(global_dim=5, candidate_dim=4, hidden_dim=16)
    global_state = torch.randn(2, 5)
    candidates = torch.randn(2, 7, 4)
    actions = torch.randint(0, 3, (2, 7))
    candidate_mask = torch.tensor([[1] * 7, [1, 1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    valid_actions = torch.ones(2, 7, 3, dtype=torch.bool)
    valid_actions[0, 0, 2] = False
    valid_actions[1, 2, 0] = False

    small_chunks = critic.counterfactual_q(global_state, candidates, actions,
                                           candidate_mask, valid_actions, chunk_size=2)
    large_chunks = critic.counterfactual_q(global_state, candidates, actions,
                                           candidate_mask, valid_actions, chunk_size=1000)
    assert torch.allclose(small_chunks, large_chunks, atol=1e-6)
    for b in range(2):
        for i in range(7):
            if not candidate_mask[b, i]:
                continue
            for a in range(3):
                if not valid_actions[b, i, a]:
                    continue
                replaced = actions.clone()
                replaced[b, i] = a
                expected = critic(global_state[b:b + 1], candidates[b:b + 1],
                                  replaced[b:b + 1], candidate_mask[b:b + 1])
                assert small_chunks[b, i, a].item() == pytest.approx(expected.item(), abs=1e-6)


def test_high_counterfactual_advantage_uses_masked_policy_expectation_and_detaches():
    torch.manual_seed(43)
    critic = HighActionSetCritic(global_dim=3, candidate_dim=2, hidden_dim=8)
    global_state = torch.randn(1, 3)
    candidates = torch.randn(1, 4, 2)
    actions = torch.tensor([[0, 1, 2, 0]])
    candidate_mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)
    valid = torch.ones(1, 4, 3, dtype=torch.bool)
    valid[0, 0, 2] = False
    probs = torch.zeros(1, 4, 3)
    probs[0, 0, :2] = torch.tensor([.25, .75])
    probs[0, 1] = torch.tensor([.2, .3, .5])
    probs[0, 2] = torch.tensor([.1, .4, .5])
    probs.requires_grad_()

    advantage = critic.counterfactual_advantages(
        global_state, candidates, actions, probs, candidate_mask, valid, chunk_size=2)
    q = critic.counterfactual_q(global_state, candidates, actions, candidate_mask, valid)
    expected = critic(global_state, candidates, actions, candidate_mask).unsqueeze(-1)
    expected = expected - (probs.detach() * q).sum(dim=-1)
    assert torch.allclose(advantage, torch.where(candidate_mask, expected, 0.0))
    assert not advantage.requires_grad
    assert torch.equal(advantage[~candidate_mask], torch.zeros_like(advantage[~candidate_mask]))

    with pytest.raises(ValueError, match="sum to one"):
        bad_probs = probs.detach().clone()
        bad_probs[0, 0, :2] = torch.tensor([.6, .5])
        critic.counterfactual_advantages(global_state, candidates, actions,
                                         bad_probs, candidate_mask, valid)


def test_high_action_set_critic_is_permutation_invariant():
    torch.manual_seed(47)
    critic = HighActionSetCritic(global_dim=3, candidate_dim=2, hidden_dim=8)
    state = torch.randn(1, 3)
    candidates = torch.randn(1, 5, 2)
    actions = torch.tensor([[0, 2, 1, 0, 1]])
    mask = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.bool)
    baseline = critic(state, candidates, actions, mask)
    permutation = torch.tensor([3, 0, 4, 2, 1])
    permuted = critic(state, candidates[:, permutation], actions[:, permutation], mask[:, permutation])
    assert torch.allclose(baseline, permuted, atol=1e-6)


def test_low_factor_critic_outputs_one_value_per_candidate_and_backpropagates():
    torch.manual_seed(53)
    critic = LowFactorCritic(global_dim=4, candidate_dim=3, prefix_dim=3, hidden_dim=16)
    state = torch.randn(2, 4)
    candidates = torch.randn(2, 6, 3)
    high_actions = torch.randint(0, 3, (2, 6))
    prefix = torch.randn(2, 6, 3)
    low_action = torch.rand(2, 6, 2)
    value = critic.value(state, candidates, high_actions, prefix)
    q = critic(state, candidates, high_actions, prefix, low_action)
    loss = (q - .01).square().mean() + (value - .01).square().mean()
    loss.backward()
    assert q.shape == value.shape == (2, 6)
    assert all(p.grad is not None for p in critic.parameters())

