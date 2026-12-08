"""Stage 1 model, baseline version (phase 3): Audio decoder -> A, Video decoder -> V.

The Sync decoder (S, phase 4) is a separate module, models/v2.py: v2 keeps this model frozen and adds S.
Class queries are frozen PE-AV text embeddings, stored as buffers so a checkpoint is self-contained.

Round-4 options (configs/model/v1_av.yaml), both off by default:
  d_audio_extra    a second audio encoder's tokens (AST, method_b/scripts/features/extract_ast.py) join PE-AV's
                   audio tokens as evidence for A. V never sees audio.
  offscreen_head   a third decoder learns the off-screen score: its queries are the audio prompts and it reads
                   audio and video tokens (and the extra audio tokens), trained on off = A and not V. It learns a
                   correction to the product rule, starting from it:
                       z_off = logit(σ(z_A)(1 − σ(z_V))) + Δ,   Δ = 0 at initialisation
                   with z_A, z_V detached, so A and V train exactly as without the head. σ(z_off) replaces the
                   product as the off-screen score O (eval/metrics.py). Learning "heard and not seen" from scratch
                   from ~0.3% positive pairs stalls; starting at the product it can only gain.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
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
        d_audio_extra: int | None = None,
        offscreen_head: bool = False,
    ):
        super().__init__()
        self.register_buffer("q_audio", text_audio.float())
        self.register_buffer("q_video", text_video.float())
        self.has_extra, self.has_offscreen = d_audio_extra is not None, bool(offscreen_head)
        num_classes, d_text = text_audio.shape
        if kind == "decoder":
            kw = {"num_classes": num_classes, "d_model": d_model, "layers": layers, "heads": heads, "dropout": dropout}
            audio_dims = [d_audio] + ([d_audio_extra] if self.has_extra else [])
            self.audio_decoder = QueryDecoder(d_text, audio_dims, **kw)  # A: can I hear X?  (audio only)
            self.video_decoder = QueryDecoder(d_text, d_video, **kw)     # V: can I see X?   (video only)
            if self.has_offscreen:                                       # off: heard but not seen? (both)
                self.offscreen_decoder = QueryDecoder(d_text, [d_audio, d_video, *audio_dims[1:]], **kw)
                nn.init.zeros_(self.offscreen_decoder.class_weight[1].weight)  # Δ = 0: start at the product rule
                nn.init.zeros_(self.offscreen_decoder.class_weight[1].bias)
        elif kind == "linear":
            if self.has_extra or self.has_offscreen:
                raise ValueError("audio_extra and offscreen_head need model.kind: decoder")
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
        extra_tokens: torch.Tensor | None = None,
        extra_pad: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Tokens (B, T, H); *_pad (B, T) True where the clip was padded (or a token is hidden by augmentation).
        extra_tokens: the second audio encoder's tokens, required exactly when the model was built with them.
        Returns logits (B, C): "audible", "visible" and, with the head, "offscreen"."""
        if self.has_extra != (extra_tokens is not None):
            raise ValueError("extra_tokens must be given exactly when the model was built with d_audio_extra")
        audio = [audio_tokens] + ([extra_tokens] if self.has_extra else [])
        audio_pads = [audio_pad] + ([extra_pad] if self.has_extra else [])
        out = {
            "audible": self.audio_decoder(self.q_audio, audio if self.has_extra else audio_tokens,
                                          audio_pads if self.has_extra else audio_pad),
            "visible": self.video_decoder(self.q_video, video_tokens, video_pad),
        }
        if self.has_offscreen:
            delta = self.offscreen_decoder(self.q_audio, [audio_tokens, video_tokens, *audio[1:]],
                                           [audio_pad, video_pad, *audio_pads[1:]])
            out["offscreen"] = product_logit(out["audible"].detach(), out["visible"].detach()) + delta.float()
        return out


def product_logit(z_a: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
    """logit(O) for the product rule O = σ(z_a)(1 − σ(z_v)), in log space (float32)."""
    log_o = (F.logsigmoid(z_a.float()) + F.logsigmoid(-z_v.float())).clamp(max=-1e-6)
    return log_o - torch.log(-torch.expm1(log_o))


def load_stage1(path: str | Path, device: str | torch.device = "cpu") -> tuple[Stage1Model, dict]:
    """Rebuild a Stage1Model from a training checkpoint (outputs/stage1/<name>/best.pt), in eval mode.

    The checkpoint holds the state dict (class queries included, as buffers) and the training config; the token
    sizes are read from the weights. Returns the model and the checkpoint dict (config, epoch, val metrics)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    sd, mc = ckpt["model"], ckpt["config"]["model"]
    first = "m_proj.1.weight" if mc["kind"] == "decoder" else "net.2.weight"
    extra = sd.get("audio_decoder.extra_proj.0.1.weight")
    model = Stage1Model(
        sd["q_audio"], sd["q_video"], d_audio=sd[f"audio_decoder.{first}"].shape[1],
        d_video=sd[f"video_decoder.{first}"].shape[1], kind=mc["kind"], d_model=mc["d_model"],
        layers=mc["layers"], heads=mc["heads"], dropout=mc["dropout"],
        d_audio_extra=None if extra is None else extra.shape[1],
        offscreen_head=any(k.startswith("offscreen_decoder.") for k in sd),
    )
    model.load_state_dict(sd)
    return model.to(device).eval(), ckpt
