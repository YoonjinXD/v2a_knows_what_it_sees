"""v3's off-screen decoder (docs/v3_design.md): "heard but not seen?" for each class, read from the A / V answers.

The frozen v1 Audio and Video decoders answer every class: z^A_j ("can class j be heard?") and z^V_j ("can it be
seen?"), 309 each. This decoder asks, for each class k, "heard but not seen?" and outputs the off-screen logit
z^off_k directly (no product rule). Its keys and values are all 618 answers, one token per answer:

    t_(j, m) = P_m(text_j) + e_m + f(z^m_j),   m in {A, V}

which class it is about (its text embedding, projected), which decoder gave it (a learned tag) and what it said
(a small MLP on the answer). So class k can read every class's answers, not only its own: "male speech" can check
V of "man speaking".

The query of class k is its text embedding plus its own two answers (own_answers, the default). With the text
alone the decoder has to find class k's two answers among 618 tokens before it can learn anything, and on planted
answers (the fixture of method_b/tests/test_v3.py, 40 epochs) it never did: off-screen mAP stayed at the class
prior (0.09) while the product rule scored 1.0; with its own answers it reached 1.0 within 4 epochs.
own_answers=False is the text-only query. The body and the class-specific readout are the v1 class-query
decoder's (QueryDecoder).
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from v2a_offscreen.models.query_decoder import QueryDecoder


def answer_features(z: torch.Tensor) -> torch.Tensor:
    """(..., C) answer logits -> (..., C, 2): its probability and its (clipped, scaled) logit."""
    z = z.float()
    return torch.stack([torch.sigmoid(z), z.clamp(-12.0, 12.0) / 6.0], dim=-1)


class AnswerDecoder(nn.Module):
    def __init__(
        self,
        text_query: torch.Tensor,
        text_audio: torch.Tensor,
        text_video: torch.Tensor,
        d_model: int = 512,
        layers: int = 2,
        heads: int = 8,
        dropout: float = 0.1,
        own_answers: bool = True,
        prior_logit: float = 0.0,
    ):
        """text_*: (C, Dt) class text embeddings: the queries, and the identity of the A and V answer tokens.
        own_answers: add class k's own two answers to its query (module docstring). prior_logit: initial per-class
        bias (logit of the off-screen rate), so training starts at the class prior, not at p = 0.5."""
        super().__init__()
        self.register_buffer("q", text_query.float().clone())
        self.register_buffer("t_a", text_audio.float().clone())
        self.register_buffer("t_v", text_video.float().clone())
        num_classes, d_text = text_audio.shape
        self.identity = nn.ModuleList(nn.Sequential(nn.LayerNorm(d_text), nn.Linear(d_text, d_model)) for _ in "AV")
        self.tag = nn.Parameter(torch.randn(2, d_model) * 0.02)
        self.value = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.own = nn.Sequential(nn.Linear(4, d_model), nn.GELU(), nn.Linear(d_model, d_model)) if own_answers else None
        self.decoder = QueryDecoder(d_text, d_model, num_classes, d_model, layers, heads, dropout)
        nn.init.constant_(self.decoder.class_bias, float(prior_logit))

    def tokens(self, z_a: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        """(B, C) answers of each decoder -> (B, 2C, d_model) keys / values: the C A answers, then the C V answers."""
        out = [self.identity[m](text) + self.tag[m] + self.value(answer_features(z))
               for m, (z, text) in enumerate(((z_a, self.t_a), (z_v, self.t_v)))]
        return self.decoder.m_proj(torch.cat(out, dim=1))

    def queries(self, z_a: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        """(B, C, d_model): class k's projected text embedding (plus its own answers, with own_answers)."""
        q = self.decoder.q_proj(self.q).unsqueeze(0).expand(z_a.shape[0], -1, -1)
        if self.own is not None:
            q = q + self.own(torch.cat([answer_features(z_a), answer_features(z_v)], dim=-1))
        return q

    def forward(self, z_a: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        """Off-screen logits (B, C)."""
        h = self.decoder.decoder(tgt=self.queries(z_a, z_v), memory=self.tokens(z_a, z_v))
        return self.decoder.readout(self.q, h)

    @torch.no_grad()
    def forward_with_attention(self, z_a: torch.Tensor, z_v: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The same logits in eval mode, plus each layer's cross-attention (B, C, 2C), mean over heads: where class
        k's query looks among the answers (columns 0 .. C-1: A answers, C .. 2C-1: V answers)."""
        h, maps = self.decoder.layers_with_attention(self.queries(z_a, z_v), self.tokens(z_a, z_v))
        return self.decoder.readout(self.q, h), maps


def load_v3(path: str | Path, device: str | torch.device = "cpu") -> tuple[AnswerDecoder, dict]:
    """Rebuild a v3 decoder from its checkpoint (outputs/stage1/<name>/best.pt; the text embeddings are buffers in
    it), in eval mode. Returns the model and the checkpoint dict (config, epoch, val metrics)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    sd, mc = ckpt["model"], ckpt["config"]["model"]
    model = AnswerDecoder(sd["q"], sd["t_a"], sd["t_v"], d_model=mc["d_model"], layers=mc["layers"],
                          heads=mc["heads"], dropout=mc["dropout"], own_answers=any(k.startswith("own.") for k in sd))
    model.load_state_dict(sd)
    return model.to(device).eval(), ckpt
