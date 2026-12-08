"""Helpers shared by the v1, v2 and v3 trainers, inference and the notebooks: device, cached tokens and their
padding masks, and run bookkeeping."""
from __future__ import annotations

import subprocess

import numpy as np
import torch

from v2a_offscreen.data.embeddings import EmbeddingStore, temporal_pool


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tokens(store: EmbeddingStore, clips: list[str], key: str, pool: int, chunk: int = 256) -> torch.Tensor:
    """Read (N, T, H) float16 tokens into RAM chunk by chunk, pooling in time on the way."""
    first = temporal_pool(store.get(key, clips[:1]).astype(np.float32), pool)
    out = np.empty((len(clips), *first.shape[1:]), dtype=np.float16)
    for i in range(0, len(clips), chunk):
        x = store.get(key, clips[i : i + chunk])
        out[i : i + chunk] = temporal_pool(x.astype(np.float32), pool).astype(np.float16) if pool > 1 else x
    return torch.from_numpy(out)


def token_lengths(lengths: np.ndarray, pool: dict, t_audio: int, t_video: int):
    """(N, 2) real audio tokens / video frames -> real token counts after temporal pooling: two LongTensors."""
    lengths = np.asarray(lengths, dtype=np.int64).reshape(-1, 2)
    la = np.clip(np.ceil(lengths[:, 0] / pool["audio"]), 1, t_audio)
    lv = np.clip(np.ceil(lengths[:, 1] / pool["video"]), 1, t_video)
    return torch.from_numpy(la.astype(np.int64)), torch.from_numpy(lv.astype(np.int64))


def load_lengths(store: EmbeddingStore, clips: list[str], pool: dict, t_audio: int, t_video: int):
    """Real (unpadded) token counts per clip after temporal pooling: two LongTensors (N,)."""
    return token_lengths(store.get("lengths", clips), pool, t_audio, t_video)


def pad_mask(lengths: torch.Tensor, t: int, device) -> torch.Tensor | None:
    """(B,) real lengths -> (B, t) True where padded, or None when nothing in the batch is padded."""
    if bool((lengths >= t).all()):
        return None
    return torch.arange(t, device=device)[None] >= lengths.to(device)[:, None]


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "?"


def to_plain(x):
    """Python floats / ints / lists only (json and torch.load(weights_only=True) both want that)."""
    if isinstance(x, dict):
        return {k: to_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_plain(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x
