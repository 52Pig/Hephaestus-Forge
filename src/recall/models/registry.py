"""Configuration-driven construction of reusable model architectures."""

from __future__ import annotations

from typing import Any, Callable, Dict

import torch.nn as nn

from api.models import MLP
from src.recall.models.xnet.xnet import XNet

ModelFactory = Callable[..., nn.Module]
MODEL_REGISTRY: Dict[str, ModelFactory] = {
    "mlp": MLP,
    "xnet": XNet,
}


def register_model(name: str, factory: ModelFactory) -> ModelFactory:
    """Register a stable architecture name; duplicate names fail explicitly."""
    key = name.strip().lower()
    if not key:
        raise ValueError("model name must not be empty")
    if key in MODEL_REGISTRY:
        raise KeyError(f"model {key!r} is already registered")
    MODEL_REGISTRY[key] = factory
    return factory


def build_model(name: str, **kwargs: Any) -> nn.Module:
    """Construct a model by configured architecture name."""
    key = name.strip().lower()
    try:
        factory = MODEL_REGISTRY[key]
    except KeyError as exc:
        raise KeyError(
            f"unknown model {name!r}; available: {', '.join(sorted(MODEL_REGISTRY))}"
        ) from exc
    model = factory(**kwargs)
    if not isinstance(model, nn.Module):
        raise TypeError(f"registered factory {key!r} did not return nn.Module")
    return model


__all__ = ["MODEL_REGISTRY", "register_model", "build_model"]
