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
        *,
        temporal_conv: bool = False,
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
        self.temporal_conv = None
        if temporal_conv:
            # Start with the baseline output and preserve its initialization RNG.
            with torch.random.fork_rng(devices=[]):
                self.temporal_conv = nn.Conv1d(d_model, d_model, 3, padding=1, groups=d_model, bias=False)
            nn.init.zeros_(self.temporal_conv.weight)

    def project_memory(self, memory: torch.Tensor, pad: torch.Tensor | None) -> torch.Tensor:
        projected = self.m_proj(memory)
        if self.temporal_conv is None:
            return projected
        conv_input = projected if pad is None else projected.masked_fill(pad.unsqueeze(-1), 0)
        return projected + self.temporal_conv(conv_input.transpose(1, 2)).transpose(1, 2)

    def forward(self, queries: torch.Tensor, memory: torch.Tensor, pad: torch.Tensor | None = None) -> torch.Tensor:
        """queries: (C, Dq) class prompts; memory: (B, T, Dm) evidence tokens; pad: (B, T) True = padding.
        Returns logits (B, C)."""
        q = self.q_proj(queries).unsqueeze(0).expand(memory.size(0), -1, -1)
        h = self.decoder(tgt=q, memory=self.project_memory(memory, pad), memory_key_padding_mask=pad)
        return self.readout(queries, h)

    def readout(self, queries: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Class-specific readout: logit_k = <h_k, W q_k + u_k> / sqrt(d) + b_k."""
        w = self.class_weight(queries) + self.class_offset                   # (C, d_model)
        return (h * w).sum(-1) * self.scale + self.class_bias

    @torch.no_grad()
    def forward_with_attention(self, queries: torch.Tensor, memory: torch.Tensor,
                               pad: torch.Tensor | None = None) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The same logits as forward() in eval mode, plus each layer's cross-attention weights: where each class
        query looks in the evidence. Returns logits (B, C) and one (B, C, T) tensor per layer (mean over heads).

        nn.TransformerDecoder does not return attention, so the pre-norm layer is written out here with the
        layer's own modules (tests/test_training.py checks that the logits match forward())."""
        x = self.q_proj(queries).unsqueeze(0).expand(memory.size(0), -1, -1)
        mem = self.project_memory(memory, pad)
        maps = []
        for layer in self.decoder.layers:
            y = layer.norm1(x)
            x = x + layer.dropout1(layer.self_attn(y, y, y, need_weights=False)[0])
            out, w = layer.multihead_attn(layer.norm2(x), mem, mem, key_padding_mask=pad, need_weights=True,
                                          average_attn_weights=True)
            x = x + layer.dropout2(out)
            y = layer.norm3(x)
            x = x + layer.dropout3(layer.linear2(layer.dropout(layer.activation(layer.linear1(y)))))
            maps.append(w)
        return self.readout(queries, self.decoder.norm(x)), maps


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
