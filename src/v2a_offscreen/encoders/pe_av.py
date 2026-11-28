"""Frozen PE-AV encoders from Meta [4] (Section 4, Step 2), through HF transformers (>= 5.23).

One forward pass of the audio-video encoder gives everything Stage 1 needs, per clip:

    audio_tokens  (250, H)   audio encoder output, 25 per second        -> Audio decoder (A)
    video_tokens  (300, H)   video encoder output, one per frame at 30 fps -> Video decoder (V)
    audio_emb     (1024,)    pooled audio, in the audio-text space       -> v0 zero-shot A
    video_emb     (1024,)    pooled video, in the video-text space       -> v0 zero-shot V
    av_emb        (1024,)    pooled fused audio-video                    -> analysis (and phase 4)
    *_cls                    the pooled [CLS] states before the heads

H = 1792 for pe-av-large, 768 for pe-av-small. The text tower (ModernBERT) gives each class prompt a
[CLS] state and three projections: text_audio (pairs with audio_emb), text_video (pairs with video_emb)
and text_av (pairs with av_emb). PE-AV is trained with a sigmoid loss, so
sigmoid(emb · text * scale + bias) is a per-pair match probability; `logit_params()` returns the scales.

The fused AV token sequence is not cached: in phase 4 the frozen fusion module is re-run on cached audio
and video tokens, because the sync training data shifts and swaps the audio.
"""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from v2a_offscreen.data.media import normalize_frames


class _ChunkedVision(nn.Module):
    """Run the per-frame vision backbone a few frames at a time (same result, far less memory)."""

    def __init__(self, inner: nn.Module, chunk: int):
        super().__init__()
        self.inner, self.chunk = inner, chunk

    def forward(self, pixel_values: torch.Tensor, **kwargs):
        parts = [self.inner(pixel_values[i : i + self.chunk], **kwargs).logits
                 for i in range(0, len(pixel_values), self.chunk)]
        return SimpleNamespace(logits=torch.cat(parts))


def best_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


VISION_HEAD = "video_model.video_encoder.embedder.vision_model.timm_model.head.weight"


def checkpoint_shape(name_or_path: str, key: str) -> list[int] | None:
    """Shape of one tensor in a safetensors checkpoint, read from the file header only (no weights loaded)."""
    import json
    import struct
    from pathlib import Path

    from transformers.utils import cached_file

    def resolve(fname: str) -> str | None:
        local = Path(name_or_path) / fname
        if local.exists():
            return str(local)
        try:
            return cached_file(name_or_path, fname)
        except OSError:
            return None

    shard = "model.safetensors"
    index = resolve("model.safetensors.index.json")
    if index:
        shard = json.loads(Path(index).read_text())["weight_map"].get(key, shard)
    path = resolve(shard)
    if not path:
        return None
    with open(path, "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    return header.get(key, {}).get("shape")


def load_config(name_or_path: str):
    """PeAudioVideoConfig with the vision head size the checkpoint actually has.

    transformers 5.23 rebuilds the nested timm vision config from config.json without its `label_names` /
    `num_classes`, so the PE-L head comes out with 2 outputs instead of 1024 and the real checkpoint fails to load
    (size mismatch). Take the size from the checkpoint's own tensor and set it explicitly.
    """
    from transformers import PeAudioVideoConfig

    config = PeAudioVideoConfig.from_pretrained(name_or_path)
    shape = checkpoint_shape(name_or_path, VISION_HEAD)
    vision = config.audio_video_config.video_config.vision_config
    if shape and vision.num_labels != shape[0]:
        vision.num_labels = shape[0]
    return config


class PEAV:
    """dtype: weight/input precision (float32 on the cluster, with bf16 autocast; float16 is much faster on a Mac).
    vision_chunk: frames per vision-backbone call (None = all at once; ~16 keeps a Mac out of swap)."""

    def __init__(
        self,
        name_or_path: str = "facebook/pe-av-large",
        device: str | None = None,
        amp: bool = True,
        dtype: torch.dtype = torch.float32,
        vision_chunk: int | None = None,
    ):
        from transformers import AutoTokenizer, PeAudioVideoModel

        self.device = torch.device(device) if device else best_device()
        config = load_config(name_or_path)
        self.model = PeAudioVideoModel.from_pretrained(name_or_path, config=config, dtype=dtype)
        self.model = self.model.eval().to(self.device)
        self.model.requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(name_or_path)
        self.amp = amp and self.device.type == "cuda" and dtype == torch.float32
        self.dtype = dtype
        if vision_chunk:
            self._chunk_vision(vision_chunk)

    @classmethod
    def from_model(cls, model, tokenizer, device: str = "cpu", dtype=torch.float32, vision_chunk=None) -> PEAV:
        """Wrap an already-built model (used by the tests with a tiny random model)."""
        self = cls.__new__(cls)
        self.device = torch.device(device)
        self.model = model.eval().to(self.device, dtype)
        self.tokenizer = tokenizer
        self.amp = False
        self.dtype = dtype
        if vision_chunk:
            self._chunk_vision(vision_chunk)
        return self

    def _chunk_vision(self, chunk: int) -> None:
        emb = self.model.audio_video_encoder.embedder.video_encoder.embedder
        if not isinstance(emb.vision_model, _ChunkedVision):
            emb.vision_model = _ChunkedVision(emb.vision_model, chunk)

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.amp else nullcontext()

    @torch.inference_mode()
    def encode_clips(
        self,
        wav: torch.Tensor,
        frames: torch.Tensor,
        real_samples: torch.Tensor | None = None,
        real_frames: torch.Tensor | None = None,
    ) -> dict[str, np.ndarray]:
        """wav: float (B, samples) at 48 kHz; frames: uint8 (B, T, H, W, 3). Returns float32 numpy arrays.

        real_samples / real_frames (B,) mark how much of each clip is real; the rest is padding and is masked
        out of the encoders' attention (outputs at padded positions are meaningless; lengths are stored).
        """
        m = self.model
        x_audio = wav.to(self.device, self.dtype)[:, None, :]
        x_video = normalize_frames(frames.to(self.device)).to(self.dtype)
        audio_mask = video_mask = None
        if real_samples is not None and bool((real_samples < wav.shape[1]).any()):
            n = real_samples.clamp(min=1920).to(self.device)  # at least one audio token
            audio_mask = (torch.arange(wav.shape[1], device=self.device)[None] < n[:, None]).long()
        if real_frames is not None and bool((real_frames < frames.shape[1]).any()):
            n = real_frames.clamp(min=1).to(self.device)
            video_mask = (torch.arange(frames.shape[1], device=self.device)[None] < n[:, None]).long()
        with self._autocast():
            av_out = m.audio_video_encoder(
                input_values=x_audio, pixel_values_videos=x_video, padding_mask=audio_mask,
                padding_mask_videos=video_mask,
            )
            a, v = av_out.audio_model_output, av_out.video_model_output
            out = {
                "audio_tokens": a.last_hidden_state,
                "video_tokens": v.last_hidden_state,
                "audio_cls": a.pooler_output,
                "video_cls": v.pooler_output,
                "av_cls": av_out.pooler_output,
                "audio_emb": m.audio_model.audio_head(a.pooler_output),
                "video_emb": m.video_model.video_head(v.pooler_output),
                "av_emb": m.audio_video_head(av_out.pooler_output),
            }
        return {k: t.float().cpu().numpy() for k, t in out.items()}

    @torch.inference_mode()
    def encode_text(self, texts: list[str], batch_size: int = 64) -> dict[str, np.ndarray]:
        m = self.model
        parts: dict[str, list[np.ndarray]] = {"text_cls": [], "text_audio": [], "text_video": [], "text_av": []}
        for i in range(0, len(texts), batch_size):
            tok = self.tokenizer(texts[i : i + batch_size], padding=True, return_tensors="pt").to(self.device)
            with self._autocast():
                out = m.text_model(**tok, output_hidden_states=True, return_dict=True)
                cls = out.hidden_states[-1][:, 0]  # same state the PE heads read
                batch = {
                    "text_cls": cls,
                    "text_audio": m.audio_model.text_audio_head(cls),
                    "text_video": m.video_model.text_video_head(cls),
                    "text_av": m.text_audio_video_head(cls),
                }
            for k, t in batch.items():
                parts[k].append(t.float().cpu().numpy())
        return {k: np.concatenate(v) for k, v in parts.items()}

    def logit_params(self) -> dict[str, float]:
        m = self.model
        return {
            "audio_text_scale": m.audio_model.text_audio_logit_scale.item(),
            "audio_text_bias": m.audio_model.text_audio_logit_bias.item(),
            "video_text_scale": m.video_model.text_video_logit_scale.item(),
            "video_text_bias": m.video_model.text_video_logit_bias.item(),
            "av_text_scale": m.text_audio_video_logit_scale.item(),
            "av_text_bias": m.text_audio_video_logit_bias.item(),
        }


def match_logits(emb: np.ndarray, text: np.ndarray, scale: float, bias: float) -> np.ndarray:
    """(N, D) clip embeddings x (C, D) text embeddings -> (N, C) float64 match logits emb·text·scale + bias.

    The embeddings are not L2-normalised (norms ~3-4 for pe-av-large), as in PE-AV's own forward pass."""
    return emb.astype(np.float64) @ text.astype(np.float64).T * scale + bias


def match_probability(emb: np.ndarray, text: np.ndarray, scale: float, bias: float) -> np.ndarray:
    """(N, D) clip embeddings x (C, D) text embeddings -> (N, C) sigmoid match probabilities."""
    return 1.0 / (1.0 + np.exp(-match_logits(emb, text, scale, bias)))
