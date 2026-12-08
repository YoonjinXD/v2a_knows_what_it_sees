"""v2's S column (phase 4): is the thing I see making the sound right now? (Section 4, Step 3; docs/v2_sync_design.md)

The Sync decoder is the same class-query decoder as A and V. Its queries are PE-AV's `text_av` prompt embeddings
(the text head that pairs with the fused audio-video embedding); its memory is one of two inputs:

    pe_fusion   PE-AV's frozen fused tokens (encoders/pe_av.py: AVFusion), computed outside this module
    learned     the raw audio tokens and the video tokens resampled to the audio rate, joined per time step and
                run through a small fusion transformer trained here from the sync examples alone (the control:
                PE-AV's pooled fusion outputs ignore timing, see the design doc, section 2)

A and V come from the frozen v1 baseline, so this module holds only what v2 adds.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .query_decoder import QueryDecoder

INPUTS = ("pe_fusion", "learned")


class LearnedFusion(nn.Module):
    """The control's fusion: LayerNorm each stream, concatenate per time step, project, add a learned position
    embedding, then a small transformer encoder across time."""

    def __init__(self, d_audio: int, d_video: int, d_model: int = 512, layers: int = 2, heads: int = 8,
                 dropout: float = 0.1, max_len: int = 512):
        super().__init__()
        self.a_norm, self.v_norm = nn.LayerNorm(d_audio), nn.LayerNorm(d_video)
        self.proj = nn.Linear(d_audio + d_video, d_model)
        self.pos = nn.Parameter(torch.randn(max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=heads, dim_feedforward=4 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, norm=nn.LayerNorm(d_model),
                                             enable_nested_tensor=False)

    def forward(self, audio: torch.Tensor, video: torch.Tensor, pad: torch.Tensor | None = None) -> torch.Tensor:
        """audio (B, T, Da) and video (B, T, Dv) at the same rate; pad (B, T) True = padding. Returns (B, T, d)."""
        x = self.proj(torch.cat([self.a_norm(audio), self.v_norm(video)], dim=-1)) + self.pos[: audio.shape[1]]
        return self.encoder(x, src_key_padding_mask=pad)


class SyncModel(nn.Module):
    def __init__(
        self,
        text_av: torch.Tensor,
        input: str = "pe_fusion",
        d_fused: int | None = None,
        d_audio: int | None = None,
        d_video: int | None = None,
        d_model: int = 512,
        layers: int = 2,
        heads: int = 8,
        dropout: float = 0.1,
        fusion_layers: int = 2,
    ):
        super().__init__()
        if input not in INPUTS:
            raise ValueError(f"unknown sync input {input!r}, expected one of {INPUTS}")
        self.input = input
        self.register_buffer("q_sync", text_av.float())
        num_classes, d_text = text_av.shape
        if input == "learned":
            self.fusion = LearnedFusion(d_audio, d_video, d_model, fusion_layers, heads, dropout)
            d_memory = d_model
        else:
            self.fusion = None
            d_memory = d_fused
        self.sync_decoder = QueryDecoder(d_text, d_memory, num_classes, d_model=d_model, layers=layers, heads=heads,
                                         dropout=dropout)

    def memory(self, fused=None, audio=None, video=None, pad=None) -> torch.Tensor:
        """What the decoder reads: PE-AV's fused tokens as given, or the learned fusion of audio and video (video
        already at the audio rate)."""
        if self.fusion is None:
            return fused
        return self.fusion(audio, video, pad)

    def forward(self, fused=None, audio=None, video=None, pad=None) -> torch.Tensor:
        """S logits (B, C). pe_fusion: `fused` (B, T, d_fused); learned: `audio` (B, T, Da) and `video` (B, T, Dv).
        pad (B, T) True where the clip is padded."""
        return self.sync_decoder(self.q_sync, self.memory(fused, audio, video, pad), pad)


def build_sync_model(cfg: dict, text_av: torch.Tensor, d_fused: int | None, d_audio: int, d_video: int) -> SyncModel:
    mc = cfg["model"]
    return SyncModel(text_av, input=cfg["input"], d_fused=d_fused, d_audio=d_audio, d_video=d_video,
                     d_model=mc["d_model"], layers=mc["layers"], heads=mc["heads"], dropout=mc["dropout"],
                     fusion_layers=mc.get("fusion_layers", 2))


def load_sync(path: str | Path, device: str | torch.device = "cpu") -> tuple[SyncModel, dict]:
    """Rebuild a SyncModel from a v2 checkpoint (outputs/stage1/<name>/best.pt), in eval mode. The sizes are read
    from the weights; the checkpoint also holds the config, the epoch and its val metrics."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    sd, cfg = ckpt["model"], ckpt["config"]
    d_memory = sd["sync_decoder.m_proj.1.weight"].shape[1]
    d_audio = d_video = None
    if cfg["input"] == "learned":
        d_audio = sd["fusion.a_norm.weight"].shape[0]
        d_video = sd["fusion.v_norm.weight"].shape[0]
    model = build_sync_model(cfg, sd["q_sync"], d_memory, d_audio, d_video)
    model.load_state_dict(sd)
    return model.to(device).eval(), ckpt
