"""Reusable sequence encoders."""

import torch
import torch.nn as nn


class PeriodGRUEncoder(nn.Module):
    """Encode a batch of sequences and return the final-layer hidden state."""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        _, h_n = self.gru(seq)
        return h_n[-1]
