"""Class-query decoder (Query2Label [6] / ML-Decoder [5] style), Section 4, Steps 3-4.

Each of the 309 class-prompt embeddings is a query. The decoder cross-attends to ONE evidence stream
only (audio tokens, or video tokens), so no module can "cheat" by looking at the other modality.

The readout is class-specific, as in Query2Label's per-class linear layer and ML-Decoder's group decoding:
logit_k = <h_k, w_k> + b_k, with w_k = W q_k + u_k (a projection of class k's prompt plus a learned per-class
offset, initialised at 0). A single shared linear head would make the logit additive in query and evidence,
so presence could only be read out through the attention pattern, which is slow to learn and fails when a
sound fills the whole clip.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class QueryDecoder(nn.Module):
    def __init__(
        self,
        d_query: int,
        d_memory: int,
        num_classes: int,
        d_model: int = 512,
        layers: int = 2,
        heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.q_proj = nn.Sequential(nn.LayerNorm(d_query), nn.Linear(d_query, d_model))
        self.m_proj = nn.Sequential(nn.LayerNorm(d_memory), nn.Linear(d_memory, d_model))
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=4 * d_model, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=layers, norm=nn.LayerNorm(d_model))
        self.class_weight = nn.Sequential(nn.LayerNorm(d_query), nn.Linear(d_query, d_model))
        self.class_offset = nn.Parameter(torch.zeros(num_classes, d_model))
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        self.scale = 1.0 / math.sqrt(d_model)

    def forward(self, queries: torch.Tensor, memory: torch.Tensor, pad: torch.Tensor | None = None) -> torch.Tensor:
        """queries: (C, Dq) class prompts; memory: (B, T, Dm) evidence tokens; pad: (B, T) True = padding.
        Returns logits (B, C)."""
        q = self.q_proj(queries).unsqueeze(0).expand(memory.size(0), -1, -1)
        h = self.decoder(tgt=q, memory=self.m_proj(memory), memory_key_padding_mask=pad)  # (B, C, d_model)
        w = self.class_weight(queries) + self.class_offset                   # (C, d_model)
        return (h * w).sum(-1) * self.scale + self.class_bias


class PooledLinear(nn.Module):
    """Simplest trained baseline: mean-pool the evidence tokens, then one linear layer over classes."""

    def __init__(self, d_memory: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_memory), nn.Dropout(dropout), nn.Linear(d_memory, num_classes))

    def forward(self, queries: torch.Tensor, memory: torch.Tensor, pad: torch.Tensor | None = None) -> torch.Tensor:
        if pad is None:
            return self.net(memory.mean(dim=1))
        keep = (~pad).unsqueeze(-1).to(memory.dtype)
        return self.net((memory * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1))
