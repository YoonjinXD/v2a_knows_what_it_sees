"""Class-query decoder (Query2Label [6] / ML-Decoder [5] style), Section 4, Steps 3-4.

Each of the 309 class-prompt embeddings is a query. The A and V decoders cross-attend to one modality only
(audio tokens, or video tokens), so neither can "cheat" by looking at the other. Evidence can come in several
streams of the same modality (PE-AV audio tokens plus a second audio encoder's tokens, v1 round 4) or, for the
learned off-screen head, of both: each stream gets its own projection and a learned source embedding, and the
decoder attends over all of them at once. With one stream, the module is exactly the original one.

The readout is class-specific, as in Query2Label's per-class linear layer and ML-Decoder's group decoding:
logit_k = <h_k, w_k> + b_k, with w_k = W q_k + u_k (a projection of class k's prompt plus a learned per-class
offset, initialised at 0). A single shared linear head would make the logit additive in query and evidence,
so presence could only be read out through the attention pattern, which is slow to learn and fails when a
sound fills the whole clip.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

Memory = torch.Tensor | Sequence[torch.Tensor]
Pad = torch.Tensor | None | Sequence[torch.Tensor | None]


class QueryDecoder(nn.Module):
    def __init__(
        self,
        d_query: int,
        d_memory: int | Sequence[int],
        num_classes: int,
        d_model: int = 512,
        layers: int = 2,
        heads: int = 8,
        dropout: float = 0.1,
    ):
        """d_memory: the token size of the one evidence stream, or a list of sizes for several streams."""
        super().__init__()
        dims = [d_memory] if isinstance(d_memory, int) else [int(d) for d in d_memory]
        self.n_sources = len(dims)
        self.q_proj = nn.Sequential(nn.LayerNorm(d_query), nn.Linear(d_query, d_model))
        self.m_proj = nn.Sequential(nn.LayerNorm(dims[0]), nn.Linear(dims[0], d_model))
        self.extra_proj = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d_model)) for d in dims[1:])
        self.source_emb = nn.Parameter(torch.randn(len(dims), d_model) * 0.02) if len(dims) > 1 else None
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=4 * d_model, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=layers, norm=nn.LayerNorm(d_model))
        self.class_weight = nn.Sequential(nn.LayerNorm(d_query), nn.Linear(d_query, d_model))
        self.class_offset = nn.Parameter(torch.zeros(num_classes, d_model))
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        self.scale = 1.0 / math.sqrt(d_model)

    def memory(self, memory: Memory, pad: Pad = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Project the evidence to d_model: one stream (B, T, Dm), or a list of streams [(B, T_i, D_i)] that are
        projected one by one, tagged with their source embedding and joined along time. pad: (B, T) True =
        padding, or one mask (or None) per stream. Returns (B, ΣT, d_model) and the joined mask (None if no
        position is masked)."""
        if isinstance(memory, torch.Tensor):
            if self.n_sources != 1:
                raise ValueError(f"this decoder reads {self.n_sources} evidence streams, got one tensor")
            return self.m_proj(memory), pad
        if len(memory) != self.n_sources:
            raise ValueError(f"this decoder reads {self.n_sources} evidence streams, got {len(memory)}")
        pads = list(pad) if pad is not None else [None] * len(memory)
        if self.n_sources == 1:
            return self.m_proj(memory[0]), pads[0]
        projs = [self.m_proj, *self.extra_proj]
        mem = torch.cat([proj(x) + self.source_emb[i] for i, (proj, x) in enumerate(zip(projs, memory))], dim=1)
        if all(p is None for p in pads):
            return mem, None
        masks = [torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device) if p is None else p
                 for x, p in zip(memory, pads)]
        return mem, torch.cat(masks, dim=1)

    def forward(self, queries: torch.Tensor, memory: Memory, pad: Pad = None) -> torch.Tensor:
        """queries: (C, Dq) class prompts; memory: (B, T, Dm) evidence tokens, or a list of streams (see
        `memory`); pad: (B, T) True = padding (one per stream for a list). Returns logits (B, C)."""
        mem, mask = self.memory(memory, pad)
        q = self.q_proj(queries).unsqueeze(0).expand(mem.size(0), -1, -1)
        h = self.decoder(tgt=q, memory=mem, memory_key_padding_mask=mask)  # (B, C, d_model)
        return self.readout(queries, h)

    def readout(self, queries: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Class-specific readout: logit_k = <h_k, W q_k + u_k> / sqrt(d) + b_k."""
        w = self.class_weight(queries) + self.class_offset                   # (C, d_model)
        return (h * w).sum(-1) * self.scale + self.class_bias

    @torch.no_grad()
    def forward_with_attention(self, queries: torch.Tensor, memory: Memory,
                               pad: Pad = None) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The same logits as forward() in eval mode, plus each layer's cross-attention weights: where each class
        query looks in the evidence. Returns logits (B, C) and one (B, C, T) tensor per layer (mean over heads;
        for several streams, T runs over the joined streams in order).

        nn.TransformerDecoder does not return attention, so the pre-norm layer is written out here with the
        layer's own modules (method_b/tests/test_v1_training.py checks that the logits match forward())."""
        mem, mask = self.memory(memory, pad)
        h, maps = self.layers_with_attention(self.q_proj(queries).unsqueeze(0).expand(mem.size(0), -1, -1), mem, mask)
        return self.readout(queries, h), maps

    @torch.no_grad()
    def layers_with_attention(self, x: torch.Tensor, mem: torch.Tensor,
                              mask: torch.Tensor | None = None) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The decoder layers on projected queries x (B, C, d_model) and projected evidence mem (B, T, d_model), in
        eval mode, returning the final (normed) slots and each layer's cross-attention (B, C, T), mean over heads."""
        maps = []
        for layer in self.decoder.layers:
            y = layer.norm1(x)
            x = x + layer.dropout1(layer.self_attn(y, y, y, need_weights=False)[0])
            out, w = layer.multihead_attn(layer.norm2(x), mem, mem, key_padding_mask=mask, need_weights=True,
                                          average_attn_weights=True)
            x = x + layer.dropout2(out)
            y = layer.norm3(x)
            x = x + layer.dropout3(layer.linear2(layer.dropout(layer.activation(layer.linear1(y)))))
            maps.append(w)
        return self.decoder.norm(x), maps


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
