"""AST, a frozen AudioSet tagger used as a second audio encoder for A (v1 round 4, `audio_extra: ast`).

MIT/ast-finetuned-audioset-10-10-0.4593 (pinned: method_b/cluster/manifests/ast-audioset.txt, revision below) is an
Audio Spectrogram Transformer fine-tuned on AudioSet's 527 sound classes (AudioSet mAP 0.459): built to answer
"which sounds are in this clip?", the question A asks. Input: 16 kHz mono audio (VGGSound's own rate) as 1024
log-mel frames of 10 ms (10.24 s; the HF feature extractor pads shorter clips), cut into 12 frequency x 101 time
patches of 16 x 16 (stride 10), then 12 transformer layers of width 768.

Kept per clip (`AST.encode`; written by method_b/scripts/features/extract_ast.py):
    tokens   (102, 768): the pooled clip token (mean of AST's two [CLS] tokens, what its classifier reads), then
             101 time steps, each the mean of the 12 frequency patches of the last layer (one step per 0.1 s)
    logits   (527,) AudioSet logits, for analysis (the A decoder reads the tokens, which already hold them)
    length   1 + the time steps that hold real audio (the rest is the extractor's padding)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

SAMPLE_RATE = 16_000
REPO = "MIT/ast-finetuned-audioset-10-10-0.4593"
REVISION = "f826b80d28226b62986cc218e5cec390b1096902"
WINDOW, HOP = 400, 160  # samples per log-mel frame (25 ms) and between frames (10 ms), Kaldi style


def load_extractor(model_dir: str | Path):
    from transformers import ASTFeatureExtractor

    return ASTFeatureExtractor.from_pretrained(model_dir)


def features(extractor, wav: np.ndarray, real: int) -> np.ndarray:
    """One clip's waveform (16 kHz, zero-padded) and its real sample count -> AST's input (1024, 128) float32.
    Only the real samples go in (at least one frame's worth), so padding looks like AST's own padding."""
    x = np.asarray(wav[: max(int(real), WINDOW)], dtype=np.float32)
    return extractor(x, sampling_rate=SAMPLE_RATE, return_tensors="np")["input_values"][0].astype(np.float32)


class AST:
    def __init__(self, model_dir: str | Path, device: str | torch.device | None = None):
        from transformers import ASTForAudioClassification

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = ASTForAudioClassification.from_pretrained(model_dir).eval().to(self.device)
        self.model.requires_grad_(False)
        c = self.model.config
        self.n_freq = (c.num_mel_bins - c.patch_size) // c.frequency_stride + 1
        self.n_time = (c.max_length - c.patch_size) // c.time_stride + 1
        self.time_stride = c.time_stride
        self.hidden, self.num_labels = c.hidden_size, c.num_labels
        self.labels = [c.id2label[i] for i in range(c.num_labels)]

    @property
    def n_tokens(self) -> int:
        return 1 + self.n_time

    def lengths(self, real_samples) -> np.ndarray:
        """Real tokens per clip: the clip token + the time steps whose first frame holds real audio."""
        real = np.asarray(real_samples, dtype=np.int64)
        frames = np.where(real >= WINDOW, 1 + (real - WINDOW) // HOP, 1)
        steps = np.clip(np.ceil(frames / self.time_stride), 1, self.n_time)
        return (1 + steps).astype(np.int32)

    @torch.no_grad()
    def encode(self, input_values: torch.Tensor) -> dict[str, np.ndarray]:
        """(B, 1024, 128) inputs -> tokens (B, 1 + n_time, hidden) and AudioSet logits (B, 527), float32."""
        out = self.model.audio_spectrogram_transformer(input_values.to(self.device, torch.float32))
        seq = out.last_hidden_state  # (B, 2 + n_freq * n_time, hidden), after AST's final LayerNorm
        b = seq.shape[0]
        # patches come frequency-major (the patch conv's (freq, time) grid flattened, time fastest)
        steps = seq[:, 2:].reshape(b, self.n_freq, self.n_time, -1).mean(dim=1)
        pooled = out.pooler_output  # (B, hidden): mean of the two [CLS] tokens, the classifier's input
        logits = self.model.classifier(pooled)
        tokens = torch.cat([pooled[:, None], steps], dim=1)
        return {"tokens": tokens.float().cpu().numpy(), "logits": logits.float().cpu().numpy()}

    def top_labels(self, logits: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        """The k AudioSet classes with the highest probability for one clip's logits."""
        p = 1 / (1 + np.exp(-np.asarray(logits, dtype=np.float64)))
        return [(self.labels[i], float(p[i])) for i in np.argsort(-p)[:k]]


def time_step_seconds(time_stride: int = 10) -> float:
    return time_stride * HOP / SAMPLE_RATE
