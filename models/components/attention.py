"""Reusable attention components shared by business models.

The modules in this file only transform tensors. They do not know about a
business domain, data paths, training objectives, or artifact locations.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    """Pre-norm Transformer encoder block for ``[batch, length, dim]`` input."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        feedforward_dim: Optional[int] = None,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        if dim <= 0 or num_heads <= 0 or dim % num_heads:
            raise ValueError("dim must be positive and divisible by num_heads")
        hidden_dim = feedforward_dim or dim * 4
        self.norm_attn = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ffn = nn.LayerNorm(dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = x
        normalized = self.norm_attn(x)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            need_weights=False,
        )
        x = residual + attended
        return x + self.feed_forward(self.norm_ffn(x))


class TransformerEncoder(nn.Module):
    """Stack of reusable Transformer blocks with optional final normalization."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_layers: int = 1,
        feedforward_dim: Optional[int] = None,
        dropout: float = 0.1,
        final_norm: bool = True,
    ) -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        self.layers = nn.ModuleList(
            TransformerBlock(dim, num_heads, feedforward_dim, dropout)
            for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(dim) if final_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        return self.norm(x)


class DINAttention(nn.Module):
    """Deep Interest Network attention over a behavior sequence.

    ``query`` is the target item/context ``[B, D]`` and ``keys`` is the
    behavior sequence ``[B, T, D]``. The returned tensor is ``[B, D]``.
    """

    def __init__(self, dim: int, hidden_dim: Optional[int] = None, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = hidden_dim or dim
        self.scorer = nn.Sequential(
            nn.Linear(dim * 4, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if query.ndim != 2 or keys.ndim != 3 or query.shape[0] != keys.shape[0]:
            raise ValueError("query must be [B,D] and keys must be [B,T,D]")
        query_seq = query.unsqueeze(1).expand_as(keys)
        features = torch.cat(
            [query_seq, keys, query_seq - keys, query_seq * keys], dim=-1
        )
        logits = self.scorer(features).squeeze(-1)
        if mask is not None:
            if mask.shape != logits.shape:
                raise ValueError("mask must match [B,T]")
            logits = logits.masked_fill(~mask.bool(), torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=-1)
        if mask is not None:
            weights = weights * mask.to(dtype=weights.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return torch.sum(weights.unsqueeze(-1) * keys, dim=1)
