"""Reusable feed-forward networks and blocks."""

from typing import Optional, Sequence

import torch
import torch.nn as nn


_ACTIVATIONS = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
}


class MLP(nn.Module):
    """Configurable fully connected network with optional hidden-layer dropout.

    Hidden widths, activation, and dropout are explicit so architectures can
    compose the same implementation without copying layer-construction logic.
    """

    def __init__(
        self,
        in_dim: int,
        widths: Sequence[int],
        out_dim: int = 1,
        act: str = "relu",
        dropout: Optional[float] = None,
        inplace_relu: bool = False,
        output_act: Optional[str] = None,
    ):
        super().__init__()
        if act not in _ACTIVATIONS:
            raise ValueError(f"Unknown activation {act!r}; choose from {sorted(_ACTIVATIONS)}")
        if output_act is not None and output_act not in _ACTIVATIONS:
            raise ValueError(
                f"Unknown output activation {output_act!r}; "
                f"choose from {sorted(_ACTIVATIONS)}"
            )

        layers = []
        previous_dim = in_dim
        for width in widths:
            layers.append(nn.Linear(previous_dim, width))
            activation_type = _ACTIVATIONS[act]
            if act == "relu":
                layers.append(activation_type(inplace=inplace_relu))
            else:
                layers.append(activation_type())
            if dropout is not None:
                layers.append(nn.Dropout(dropout))
            previous_dim = width
        layers.append(nn.Linear(previous_dim, out_dim))
        if output_act is not None:
            layers.append(_ACTIVATIONS[output_act]())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def num_params(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


class MLPBlock(MLP):
    """Single hidden-layer Linear -> ReLU -> Dropout -> Linear block."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__(
            in_dim=in_dim,
            widths=[hidden_dim],
            out_dim=out_dim,
            act="relu",
            dropout=dropout,
            inplace_relu=True,
        )
