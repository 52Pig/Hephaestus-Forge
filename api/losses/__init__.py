"""Reusable objective modules for supervised model training."""

from api.losses.multitask import (
    MultiTaskLossOutput,
    MultiTaskObjective,
    OBJECTIVES,
    build_objective,
    build_target_criterion,
)
from api.losses.policy import GRPOConfig, GRPOLossOutput, grpo_listwise_objective
from api.losses.ranking import (
    ApproxNDCGLoss,
    ListMLELoss,
    ListwiseRankingLoss,
    NeuralNDCGLoss,
    PairwiseLogisticLoss,
    RankNetLoss,
    StableListwiseSoftmaxLoss,
)
from api.losses.registry import ObjectiveRegistry

__all__ = [
    "ObjectiveRegistry",
    "OBJECTIVES",
    "build_objective",
    "build_target_criterion",
    "MultiTaskObjective",
    "MultiTaskLossOutput",
    "ListwiseRankingLoss",
    "ApproxNDCGLoss",
    "NeuralNDCGLoss",
    "RankNetLoss",
    "StableListwiseSoftmaxLoss",
    "ListMLELoss",
    "PairwiseLogisticLoss",
    "GRPOLossOutput",
    "GRPOConfig",
    "grpo_listwise_objective",
]
