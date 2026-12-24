"""Reusable objective modules for supervised model training."""

from training.objectives.multitask import (
    MultiTaskLossOutput,
    MultiTaskObjective,
    OBJECTIVES,
    build_objective,
    build_target_criterion,
)
from training.objectives.policy import GRPOConfig, GRPOLossOutput, grpo_listwise_objective
from training.objectives.ranking import (
    ApproxNDCGLoss,
    ListMLELoss,
    ListwiseRankingLoss,
    NeuralNDCGLoss,
    PairwiseLogisticLoss,
    RankNetLoss,
    StableListwiseSoftmaxLoss,
)
from training.objectives.registry import ObjectiveRegistry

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
