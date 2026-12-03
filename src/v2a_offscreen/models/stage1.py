"""Stage 1 model, baseline version (phase 3): Audio decoder -> A, Video decoder -> V.

The Sync decoder (S, phase 4) is a separate module, models/sync.py: v2 keeps this model frozen and adds S.
Class queries are frozen PE-AV text embeddings, stored as buffers so a checkpoint is self-contained.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .query_decoder import PooledLinear, QueryDecoder


class Stage1Model(nn.Module):
    def __init__(
        self,
        text_audio: torch.Tensor,
        text_video: torch.Tensor,
        d_audio: int,
        d_video: int,
        kind: str = "decoder",
        d_model: int = 512,
        layers: int = 2,
        heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.register_buffer("q_audio", text_audio.float())
        self.register_buffer("q_video", text_video.float())
        num_classes, d_text = text_audio.shape
        if kind == "decoder":
            kw = dict(num_classes=num_classes, d_model=d_model, layers=layers, heads=heads, dropout=dropout)
            self.audio_decoder = QueryDecoder(d_text, d_audio, **kw)  # A: can I hear X?  (audio only)
            self.video_decoder = QueryDecoder(d_text, d_video, **kw)  # V: can I see X?   (video only)
        elif kind == "linear":
            self.audio_decoder = PooledLinear(d_audio, num_classes, dropout)
            self.video_decoder = PooledLinear(d_video, num_classes, dropout)
        else:
            raise ValueError(f"unknown model kind {kind!r}")

    def forward(
        self,
        audio_tokens: torch.Tensor,
        video_tokens: torch.Tensor,
        audio_pad: torch.Tensor | None = None,
        video_pad: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Tokens (B, T, H); *_pad (B, T) True where the clip was padded (short clips)."""
        return {
            "audible": self.audio_decoder(self.q_audio, audio_tokens, audio_pad),
            "visible": self.video_decoder(self.q_video, video_tokens, video_pad),
        }


def load_stage1(path: str | Path, device: str | torch.device = "cpu") -> tuple[Stage1Model, dict]:
    """Rebuild a Stage1Model from a training checkpoint (outputs/stage1/<name>/best.pt), in eval mode.

    The checkpoint holds the state dict (class queries included, as buffers) and the training config; the token
    sizes are read from the weights. Returns the model and the checkpoint dict (config, epoch, val metrics)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    sd, mc = ckpt["model"], ckpt["config"]["model"]
    first = "m_proj.1.weight" if mc["kind"] == "decoder" else "net.2.weight"
    model = Stage1Model(
        sd["q_audio"], sd["q_video"], d_audio=sd[f"audio_decoder.{first}"].shape[1],
        d_video=sd[f"video_decoder.{first}"].shape[1], kind=mc["kind"], d_model=mc["d_model"],
        layers=mc["layers"], heads=mc["heads"], dropout=mc["dropout"],
    )
    model.load_state_dict(sd)
    return model.to(device).eval(), ckpt
