"""Reusable objective modules for supervised model training."""

from src.training.objectives.multitask import (
    MultiTaskLossOutput,
    MultiTaskObjective,
    OBJECTIVES,
    build_objective,
    build_target_criterion,
)
from src.training.objectives.policy import GRPOConfig, GRPOLossOutput, grpo_listwise_objective
from src.training.objectives.ranking import (
    ApproxNDCGLoss,
    ListMLELoss,
    ListwiseRankingLoss,
    NeuralNDCGLoss,
    PairwiseLogisticLoss,
    RankNetLoss,
    StableListwiseSoftmaxLoss,
)
from src.training.objectives.registry import ObjectiveRegistry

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
