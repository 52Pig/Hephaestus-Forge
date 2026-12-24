"""Reusable adapters for precomputed embedding vectors."""

import torch
import torch.nn as nn


class TextEmbeddingAdapter(nn.Module):
    """Project frozen input embeddings into a trainable model space."""

    def __init__(self, raw_dim: int, adapter_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(raw_dim, adapter_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, text_emb: torch.Tensor) -> torch.Tensor:
        return self.net(text_emb)
