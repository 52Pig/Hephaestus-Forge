"""Public model components: composition, gradients, and legacy import contracts."""

import torch
import torch.nn as nn

from api.components import (
    DINAttention,
    MLP,
    MLPBlock,
    PeriodGRUEncoder,
    TextEmbeddingAdapter,
    TransformerEncoder,
)


def test_public_components_compose_in_a_custom_network():
    class CustomNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.adapter = TextEmbeddingAdapter(12, 8, dropout=0.0)
            self.sequence = PeriodGRUEncoder(8, 6)
            self.head = MLPBlock(6, 10, 2, dropout=0.0)

        def forward(self, embedding):
            encoded = self.adapter(embedding)
            pooled = self.sequence(encoded)
            return self.head(pooled)

    model = CustomNetwork()
    inputs = torch.randn(4, 5, 12)
    output = model(inputs)
    output.square().mean().backward()

    assert output.shape == (4, 2)
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_public_attention_components_support_transformer_and_din_composition():
    sequence = torch.randn(2, 5, 8)
    encoded = TransformerEncoder(8, num_heads=2, num_layers=2, dropout=0.0)(sequence)
    query = torch.randn(2, 8)
    pooled = DINAttention(8, dropout=0.0)(
        query,
        encoded,
        mask=torch.tensor([[True, True, True, False, False], [True] * 5]),
    )
    assert encoded.shape == sequence.shape
    assert pooled.shape == query.shape
    pooled.square().mean().backward()



def test_variable_depth_mlp_preserves_baseline_state_dict_layout():
    from src.models.xnet_baselines import MLP as XNetBaselineMLP

    generic = MLP(4, [7, 5], out_dim=3, act="gelu")
    baseline = XNetBaselineMLP(4, [7, 5], out_dim=3, act="gelu")
    baseline.load_state_dict(generic.state_dict(), strict=True)

    assert generic(torch.randn(2, 4)).shape == (2, 3)
    assert list(generic.state_dict()) == list(baseline.state_dict())



def test_predictor_group_encoder_reuses_mlp_with_compatible_parameter_layout():
    from src.models.multi_target_predictor import GroupEncoder

    encoder = GroupEncoder(input_dim=9, hidden_dim=6, output_dim=3, dropout=0.0)
    output = encoder(torch.randn(5, 9))

    assert output.shape == (5, 3)
    assert torch.all(output >= 0)
    assert list(encoder.state_dict()) == [
        "net.0.weight",
        "net.0.bias",
        "net.3.weight",
        "net.3.bias",
    ]



def test_configured_objectives_compose_weighted_pointwise_tasks():
    from src.training.objectives import MultiTaskObjective, build_objective

    objective = MultiTaskObjective(
        criteria={
            "regression": build_objective("mse"),
            "binary": build_objective("bce_with_logits"),
        },
        task_weights={"binary": 0.5},
    )
    regression = torch.tensor([1.0, 2.0, 4.0], requires_grad=True)
    binary_logits = torch.zeros(3, requires_grad=True)
    sample_weights = torch.tensor([1.0, 2.0, 1.0])

    result = objective(
        predictions={"regression": regression, "binary": binary_logits},
        targets={
            "regression": torch.zeros(3),
            "binary": torch.tensor([1.0, 0.0, 1.0]),
        },
        sample_weights=sample_weights,
        masks={"regression": torch.tensor([True, True, False])},
    )

    assert set(result.per_task) == {"regression", "binary"}
    assert torch.allclose(result.per_task["regression"], torch.tensor(3.0))
    assert torch.allclose(result.per_task["binary"], torch.log(torch.tensor(2.0)))
    result.total.backward()
    assert regression.grad is not None
    assert binary_logits.grad is not None


def test_objective_registry_rejects_duplicates_and_reports_unknown_names():
    from src.training.objectives.registry import ObjectiveRegistry

    registry = ObjectiveRegistry()
    registry.register("custom", lambda value: value)
    assert registry.build("CUSTOM", value=7) == 7

    try:
        registry.register("custom", lambda: None)
    except KeyError:
        pass
    else:
        raise AssertionError("duplicate objective registrations must fail")

    try:
        registry.build("missing")
    except KeyError as error:
        assert "custom" in str(error)
    else:
        raise AssertionError("unknown objective names must fail clearly")


def test_model_registry_builds_builtin_and_custom_architectures():
    from src.models.registry import build_model, register_model

    builtin = build_model("mlp", in_dim=3, widths=[5], out_dim=2)
    assert builtin(torch.randn(4, 3)).shape == (4, 2)

    class TinyCustomNetwork(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.layer = nn.Linear(width, 1)

        def forward(self, inputs):
            return self.layer(inputs)

    register_model("test_tiny_custom_network", TinyCustomNetwork)
    custom = build_model("test_tiny_custom_network", width=4)
    assert custom(torch.randn(2, 4)).shape == (2, 1)


def test_grpo_objective_is_public_and_configurable():
    from src.training.objectives import GRPOConfig, grpo_listwise_objective

    scores = torch.randn(10, requires_grad=True)
    rewards = torch.linspace(-0.1, 0.1, 10)
    dates = ["2026-01-02"] * 10

    torch.manual_seed(17)
    unweighted = grpo_listwise_objective(
        scores, dates, rewards, config=GRPOConfig(min_samples_per_day=2), group_size_limit=64
    )
    torch.manual_seed(17)
    direct = grpo_listwise_objective(
        scores,
        dates,
        rewards,
        group_size_limit=64,
    )
    weighted = grpo_listwise_objective(
        scores,
        dates,
        rewards,
        config=GRPOConfig(min_samples_per_day=2),
        head_weight_beta=1.0,
    )

    assert unweighted.num_groups == direct.num_groups == 1
    assert unweighted.num_samples == direct.num_samples == 10
    assert torch.allclose(unweighted.loss, direct.loss)
    assert weighted.num_groups == 1
    assert torch.isfinite(weighted.loss)
    (unweighted.loss + weighted.loss).backward()
    assert scores.grad is not None
    assert torch.isfinite(scores.grad).all()



def test_pairwise_logistic_objective_orders_positive_scores_and_has_gradients():
    from src.training.objectives import PairwiseLogisticLoss

    positive = torch.tensor([2.0, 3.0], requires_grad=True)
    negative = torch.tensor([-1.0, 0.0], requires_grad=True)
    objective = PairwiseLogisticLoss()
    loss = objective(positive, negative)
    loss.backward()

    assert loss.item() < 0.1
    assert positive.grad is not None
    assert negative.grad is not None



def test_multitask_objective_supports_single_sample_and_zero_weight_masks():
    from src.training.objectives import MultiTaskObjective, build_objective

    objective = MultiTaskObjective({"regression": build_objective("mse")})
    prediction = torch.tensor([2.0], requires_grad=True)
    result = objective(
        predictions={"regression": prediction},
        targets={"regression": torch.tensor([0.0])},
        sample_weights=torch.tensor([0.0]),
    )
    assert result.total.item() == 0.0
    result.total.backward()
    assert prediction.grad is not None
    assert prediction.grad.item() == 0.0

    single_objective = MultiTaskObjective({"regression": build_objective("mse")})
    single_result = single_objective(
        predictions={"regression": prediction.squeeze()},
        targets={"regression": torch.tensor(0.0)},
        sample_weights=torch.tensor([2.0]),
    )
    assert single_result.total.item() == 4.0



def test_multi_target_predictor_uses_shared_objectives_for_pointwise_and_listwise_tasks():
    from config.config import ModelConfig
    from src.models.multi_target_predictor import MultiTargetPredictor

    config = ModelConfig()
    config.predictor_hidden_dims = [8, 4]
    config.sector_embedding_dim = 3
    config.lstm_hidden_size = 0
    config.predictor_use_batch_norm = False
    config.target_columns = [
        "next_2d_simple_return",
        "next_1d_buy_timing",
        "next_2d_rank_score",
    ]
    model = MultiTargetPredictor(
        config,
        num_numerical_features=4,
        num_sectors=5,
        num_global_features=0,
    )

    predictions = {
        "next_2d_simple_return": torch.tensor([0.2, -0.1, 0.4], requires_grad=True),
        "next_1d_buy_timing": torch.tensor([0.6, 0.3, 0.9], requires_grad=True),
        "next_2d_rank_score": torch.tensor([0.7, 0.4, 0.2], requires_grad=True),
    }
    targets = {
        "next_2d_simple_return": torch.tensor([0.1, -0.2, 0.3]),
        "next_1d_buy_timing": torch.tensor([1.0, 0.0, 1.0]),
        "next_2d_rank_score": torch.tensor([0.8, 0.3, 0.1]),
    }

    loss, per_task = model.compute_loss(
        predictions,
        targets,
        {name: 1.0 for name in predictions},
        sample_weights=torch.ones(3),
        dates=["2026-01-02"] * 3,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert set(per_task) == set(predictions)
    assert not any(key.startswith("pointwise_objective.") for key in model.state_dict())
    assert all(prediction.grad is not None for prediction in predictions.values())
