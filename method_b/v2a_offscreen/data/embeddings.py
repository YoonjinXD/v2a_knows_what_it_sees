"""Cached frozen-encoder outputs, read by v0 / training. All caches share one shard layout:
  PE-AV           method_b/scripts/features/extract_embeddings.py   (below)
  AST (round 4)   method_b/scripts/features/extract_ast.py          ast_tokens, ast_logits, lengths; no text.npz
  DAC-VAE + PE-Core (the talk's alternative encoders)
                  method_b/scripts/features/extract_dacvae_pe_core.py   audio_tokens (N, 250, 128),
                  video_tokens (N, 8, 1024), lengths, video_frame_indices;
                  no text.npz, so training reads PE-AV's (config `text_queries`)

Layout (one directory per encoder, e.g. data/embeddings/pe-av-large/):

    meta.yaml                       encoder, preprocessing, dims, logit scales, templates
    text.npz                        classes, templates, text_cls / text_audio / text_video / text_av
                                    each (n_templates, 309, D)
    shard_000_of_008/
        ids.txt                     clip ids, one per row
        audio_tokens.npy            (N, 250, H) float16
        video_tokens.npy            (N, 300, H) float16
        audio_emb.npy ...           (N, D) float32 pooled embeddings (see POOLED)
        lengths.npy                 (N, 2) int32: real audio tokens, real video frames
        done.npy                    (N,) bool, rows written so far (extraction is resumable)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

TOKENS = ["audio_tokens", "video_tokens"]
POOLED = ["audio_emb", "video_emb", "av_emb", "audio_cls", "video_cls", "av_cls"]


class EmbeddingStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        shards = sorted(p for p in self.root.glob("shard_*") if (p / "ids.txt").exists())
        if not shards:
            raise FileNotFoundError(f"no shards under {self.root}")
        self.meta = yaml.safe_load((self.root / "meta.yaml").read_text())
        self._arrays: list[dict[str, np.ndarray]] = []
        self._loc: dict[str, tuple[int, int]] = {}
        for si, shard in enumerate(shards):
            ids = (shard / "ids.txt").read_text().split()
            done = np.load(shard / "done.npy")
            # every array the shard holds (PE-AV: TOKENS, POOLED, lengths; AST: ast_tokens, ast_logits, lengths)
            arrays = {p.name[: -len(".npy")]: np.load(p, mmap_mode="r") for p in sorted(shard.glob("*.npy"))
                      if not p.name.startswith("done")}
            if done.shape != (len(ids),) or any(len(a) != len(ids) for a in arrays.values()):
                raise ValueError(f"{shard}: array row counts do not match ids.txt")
            self._arrays.append(arrays)
            for row, (clip, ok) in enumerate(zip(ids, done)):
                if ok:
                    if clip in self._loc:
                        raise ValueError(f"{shard}: clip {clip} is also in an earlier shard")
                    self._loc[clip] = (si, row)

    def __contains__(self, clip: str) -> bool:
        return clip in self._loc

    def __len__(self) -> int:
        return len(self._loc)

    @property
    def ids(self) -> list[str]:
        return sorted(self._loc)

    def get(self, key: str, clips: list[str]) -> np.ndarray:
        """Stack one array for the given clips (in order)."""
        return np.stack([self._arrays[s][key][r] for s, r in (self._loc[c] for c in clips)])

    def text(self, path: str | Path | None = None) -> dict[str, np.ndarray]:
        """The class-prompt text embeddings: this store's text.npz, or another one (a cache without text)."""
        with np.load(self.root / "text.npz" if path is None else path, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}


def temporal_pool(x: np.ndarray, k: int) -> np.ndarray:
    """Average non-overlapping windows of k steps along axis -2: (..., T, H) -> (..., T // k, H)."""
    if k <= 1:
        return x
    t = x.shape[-2] // k * k
    return x[..., :t, :].reshape(*x.shape[:-2], t // k, k, x.shape[-1]).mean(axis=-2)
