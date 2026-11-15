"""Stage 1 model: three separate decoders -> 309 x 3 table of (A, V, S) logits."""
import torch
from torch import nn

from .query_decoder import QueryDecoder


class Stage1Model(nn.Module):
    def __init__(self, dim: int = 1024, layers: int = 2, heads: int = 8, dropout: float = 0.1,
                 use_sync: bool = True):
        super().__init__()
        kw = dict(dim=dim, layers=layers, heads=heads, dropout=dropout)
        self.audio_decoder = QueryDecoder(**kw)   # A: can I hear X?   (audio only)
        self.video_decoder = QueryDecoder(**kw)   # V: can I see X?    (video only)
        self.sync_decoder = QueryDecoder(**kw) if use_sync else None  # S: fused AV only

    def forward(self, text: torch.Tensor, audio: torch.Tensor, video: torch.Tensor,
                fused: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        logits = {
            "audible": self.audio_decoder(text, audio),
            "visible": self.video_decoder(text, video),
        }
        if self.sync_decoder is not None and fused is not None:
            logits["sync"] = self.sync_decoder(text, fused)
        return logits
