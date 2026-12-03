"""Decode one clip into the fixed-size inputs PE-AV expects.

PE-AV (all-frames variants) is trained on 30 fps video at 336x336 and 48 kHz mono audio, which the audio
encoder turns into 25 tokens per second. VGGSound clips are ~10 s, 16 kHz mono, at mixed frame rates
(25 / 29.97 / 30 fps) and resolutions, so every clip is brought to exactly:

    audio  480,000 samples at 48 kHz (10 s)           -> 250 audio tokens
    video  300 frames at 30 fps, 336x336 RGB uint8    -> 300 video tokens

Frames are picked by timestamp (the last frame shown at each 1/30 s tick), so a 25 fps clip repeats every
5th frame instead of being played back faster. Shorter clips are padded (last frame held, audio zero-padded)
and their true lengths are returned so the padding can be masked or reported.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.functional as AF

SAMPLE_RATE = 48_000
FPS = 30
SECONDS = 10.0
FRAME_SIZE = 336
AUDIO_TOKENS_PER_SECOND = 25


def load_audio(path: str | Path, seconds: float = SECONDS, sample_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """-> (float32 waveform of exactly seconds * sample_rate samples, number of real samples)."""
    with av.open(str(path)) as c:
        sr = c.streams.audio[0].codec_context.sample_rate
        to_mono = av.AudioResampler(format="flt", layout="mono", rate=sr)  # float32 mono, native rate
        chunks = [f.to_ndarray().reshape(-1) for frame in c.decode(audio=0) for f in to_mono.resample(frame)]
        chunks += [f.to_ndarray().reshape(-1) for f in to_mono.resample(None)]  # flush
    wav = torch.from_numpy(np.concatenate(chunks).astype(np.float32))
    if sr != sample_rate:
        wav = AF.resample(wav, sr, sample_rate)
    n = int(round(seconds * sample_rate))
    real = min(len(wav), n)
    out = torch.zeros(n, dtype=torch.float32)
    out[:real] = wav[:real]
    return out.numpy(), real


def load_frames(
    path: str | Path, fps: int = FPS, seconds: float = SECONDS, size: int = FRAME_SIZE
) -> tuple[np.ndarray, int]:
    """-> (uint8 array (fps * seconds, size, size, 3), number of frames inside the real video length).

    Resizing matches the HF PeVideoVideoProcessor: squash to size x size, bilinear with antialiasing.
    """
    out = np.zeros((round(seconds * fps), size, size, 3), dtype=np.uint8)
    real = 0
    previous_index = -1
    for i, (frame, index, valid) in enumerate(iter_video_frames(path, fps, seconds)):
        if index != previous_index:
            rgb = _resize(frame.to_ndarray(format="rgb24"), size)
            previous_index = index
        out[i] = rgb
        if valid:
            real = i + 1
    return out, real


def iter_video_frames(
    path: str | Path, fps: int = FPS, seconds: float = SECONDS,
) -> Iterator[tuple[av.VideoFrame, int, bool]]:
    """Yield the decoded frame, its index, and validity for each regular time-grid position."""
    ticks = np.arange(round(seconds * fps)) / fps
    filled = 0
    last = None
    with av.open(str(path)) as c:
        duration = float(c.duration / av.time_base) if c.duration else seconds
        stream = c.streams.video[0]
        stream.thread_type = "AUTO"
        for index, frame in enumerate(c.decode(video=0)):
            t = frame.time if frame.time is not None else filled / fps
            covered = last if last is not None else (frame, index)
            while filled < len(ticks) and ticks[filled] < t - 1e-6:
                yield (*covered, True)
                filled += 1
            if filled >= len(ticks):
                return
            last = (frame, index)
        if last is not None:
            for tick in ticks[filled:]:
                yield (*last, bool(tick < duration))


def _resize(rgb: np.ndarray, size: int) -> np.ndarray:
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float()
    x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return x[0].permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).numpy()


def normalize_frames(frames: torch.Tensor) -> torch.Tensor:
    """uint8 (..., T, H, W, 3) -> float (..., T, 3, H, W) in [-1, 1] (PE: mean 0.5, std 0.5)."""
    x = frames.float().div(255.0).sub(0.5).div(0.5)
    return x.movedim(-1, -3)
