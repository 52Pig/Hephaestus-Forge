"""Composable objectives for supervised single- and multi-task learning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional

import torch
import torch.nn as nn

from src.training.objectives.registry import ObjectiveRegistry
from src.training.objectives.ranking import (
    ApproxNDCGLoss,
    ListMLELoss,
    ListwiseRankingLoss,
    NeuralNDCGLoss,
    PairwiseLogisticLoss,
    RankNetLoss,
    StableListwiseSoftmaxLoss,
)


OBJECTIVES: ObjectiveRegistry[nn.Module] = ObjectiveRegistry()
for _name, _factory in (
    ("mse", nn.MSELoss),
    ("mae", nn.L1Loss),
    ("bce", nn.BCELoss),
    ("bce_with_logits", nn.BCEWithLogitsLoss),
    ("huber", nn.HuberLoss),
    ("smooth_l1", nn.SmoothL1Loss),
):
    OBJECTIVES.register(_name, _factory)

for _name, _factory in (
    ("listnet", ListwiseRankingLoss),
    ("approx_ndcg", ApproxNDCGLoss),
    ("neural_ndcg", NeuralNDCGLoss),
    ("ranknet", RankNetLoss),
    ("stable_listwise_softmax", StableListwiseSoftmaxLoss),
    ("listmle", ListMLELoss),
    ("pairwise_logistic", PairwiseLogisticLoss),
):
    OBJECTIVES.register(_name, _factory)


def build_target_criterion(target_name: str, binary_output: bool) -> nn.Module:
    """Select the project's standard pointwise criterion for a target."""
    if binary_output:
        return build_objective("bce")
    if "return" in target_name:
        return build_objective("smooth_l1", beta=0.1)
    return build_objective("mse")


def build_objective(name: str, **kwargs: object) -> nn.Module:
    """Build a named pointwise or ranking objective from configuration."""
    if name.strip().lower() in {
        "mse", "mae", "bce", "bce_with_logits", "huber", "smooth_l1"
    }:
        kwargs.setdefault("reduction", "none")
    return OBJECTIVES.build(name, **kwargs)


@dataclass(frozen=True)
class MultiTaskLossOutput:
    total: torch.Tensor
    per_task: Mapping[str, torch.Tensor]


def _reduce_elements(
    values: torch.Tensor,
    mask: Optional[torch.Tensor],
    sample_weights: Optional[torch.Tensor],
) -> torch.Tensor:
    if values.ndim == 0:
        scale = torch.ones_like(values)
        if mask is not None:
            scalar_mask = mask.to(device=values.device, dtype=torch.bool)
            if scalar_mask.numel() != 1:
                raise ValueError("a scalar objective requires a scalar mask")
            scale = scale * scalar_mask.reshape(())
        if sample_weights is not None:
            scalar_weight = sample_weights.to(
                device=values.device, dtype=values.dtype
            )
            if scalar_weight.numel() != 1:
                raise ValueError("a scalar objective requires one sample weight")
            scale = scale * scalar_weight.reshape(())
        return values * (scale > 0).to(values.dtype)

    scale = torch.ones_like(values)
    if mask is not None:
        expanded_mask = mask.to(device=values.device, dtype=torch.bool)
        if expanded_mask.ndim == 1 and values.ndim > 1:
            expanded_mask = expanded_mask.reshape(
                expanded_mask.shape[0], *([1] * (values.ndim - 1))
            )
        try:
            scale = scale * expanded_mask.expand_as(values)
        except RuntimeError as exc:
            raise ValueError("mask shape is not broadcastable to objective output") from exc

    if sample_weights is not None:
        weights = sample_weights.to(device=values.device, dtype=values.dtype)
        if weights.ndim == 1 and values.ndim > 1:
            weights = weights.reshape(weights.shape[0], *([1] * (values.ndim - 1)))
        try:
            scale = scale * weights.expand_as(values)
        except RuntimeError as exc:
            raise ValueError(
                "sample_weights shape is not broadcastable to objective output"
            ) from exc

    denominator = scale.sum()
    safe_denominator = torch.where(
        denominator > 0, denominator, torch.ones_like(denominator)
    )
    safe_values = torch.where(scale == 0, torch.zeros_like(values), values)
    return (safe_values * scale).sum() / safe_denominator


class MultiTaskObjective(nn.Module):
    """Compose task-specific criteria and explicit task/sample weights.

    Criteria should usually be constructed with reduction='none' when masks or
    sample weights are used. A scalar ranking objective can be mixed with
    pointwise objectives, but weighting then applies at task level only.
    """

    def __init__(
        self,
        criteria: Mapping[str, nn.Module],
        task_weights: Optional[Mapping[str, float]] = None,
    ) -> None:
        super().__init__()
        if not criteria:
            raise ValueError("at least one task criterion is required")
        if any("." in name for name in criteria):
            raise ValueError("task names may not contain '.'")
        self.task_names = tuple(criteria)
        self.criteria = nn.ModuleDict(dict(criteria))
        self.task_weights = {
            name: float((task_weights or {}).get(name, 1.0))
            for name in self.task_names
        }

    def add_task(self, name: str, criterion: nn.Module, weight: float = 1.0) -> None:
        """Add a criterion for a newly configured task without replacing others."""
        if "." in name:
            raise ValueError("task names may not contain '.'")
        if name in self.criteria:
            raise KeyError(f"criterion for task {name!r} already exists")
        self.criteria[name] = criterion
        self.task_names = (*self.task_names, name)
        self.task_weights[name] = float(weight)

    def forward(
        self,
        predictions: Mapping[str, torch.Tensor],
        targets: Mapping[str, torch.Tensor],
        sample_weights: Optional[torch.Tensor] = None,
        masks: Optional[Mapping[str, torch.Tensor]] = None,
        task_weights: Optional[Mapping[str, float]] = None,
    ) -> MultiTaskLossOutput:
        unknown = set(predictions).difference(self.task_names)
        if unknown:
            raise KeyError(f"no criterion configured for tasks: {sorted(unknown)}")
        losses: Dict[str, torch.Tensor] = {}
        for name in self.task_names:
            if name not in predictions or name not in targets:
                continue
            raw = self.criteria[name](predictions[name], targets[name])
            losses[name] = _reduce_elements(
                raw,
                (masks or {}).get(name),
                sample_weights,
            )

        if not losses:
            reference = next(iter(predictions.values()), None)
            if reference is None:
                raise ValueError("predictions must contain at least one tensor")
            total = reference.sum() * 0.0
        else:
            weights = task_weights or self.task_weights
            total = sum(
                loss * float(weights.get(name, 1.0))
                for name, loss in losses.items()
            )
        return MultiTaskLossOutput(total=total, per_task=losses)
