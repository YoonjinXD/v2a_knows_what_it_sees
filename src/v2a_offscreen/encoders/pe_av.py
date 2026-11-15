"""Frozen PE-AV encoders from Meta [4] (Section 4, Step 2).

  video  (300 frames)  -> (300, 1024)
  audio  (10 s wave)   -> (250, 1024)
  text   (309 names)   -> (309, 1024), computed once and cached
  AV fusion            -> (250, 1024)

All weights stay frozen. Run once over the dataset and cache to data/embeddings/
so training only touches the small decoders.
"""
import torch


class PEAVEncoder(torch.nn.Module):
    def __init__(self, checkpoint: str):
        super().__init__()
        raise NotImplementedError("TODO: load PE-AV checkpoint and freeze all parameters")

    @torch.no_grad()
    def encode_video(self, frames: torch.Tensor) -> torch.Tensor: ...

    @torch.no_grad()
    def encode_audio(self, waveform: torch.Tensor) -> torch.Tensor: ...

    @torch.no_grad()
    def encode_text(self, class_names: list[str]) -> torch.Tensor: ...

    @torch.no_grad()
    def fuse(self, video_rows: torch.Tensor, audio_rows: torch.Tensor) -> torch.Tensor: ...
