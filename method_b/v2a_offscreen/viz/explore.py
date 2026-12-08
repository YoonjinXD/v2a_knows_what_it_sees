"""Helpers for the exploration notebooks (notebooks/*.ipynb): pick local clips, look at them, run PE-AV on them.

Only train/val clips: the test split stays locked until the final evaluation.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from v2a_offscreen.data.media import FPS, load_audio, load_frames
from v2a_offscreen.eval.report import AnswerKey, split_ids


def repo_root(start: str | Path = ".") -> Path:
    p = Path(start).resolve()
    for q in [p, *p.parents]:
        if (q / "configs" / "data" / "vggsound.yaml").exists():
            return q
    raise FileNotFoundError("run the notebook from inside the repository")


def setup(start: str | Path = ".") -> tuple[dict, AnswerKey]:
    """chdir to the repo root (config paths are relative to it); return the data config and the answer key."""
    os.chdir(repo_root(start))
    cfg = yaml.safe_load(Path("configs/data/vggsound.yaml").read_text())
    return cfg, AnswerKey(cfg)


def local_clips(cfg: dict, split: str = "val") -> list[str]:
    """Clips of a split that are on this machine (excluded clips already dropped)."""
    if split == "test":
        raise ValueError("the test split is locked until the final evaluation")
    d = Path(cfg["clips_dir"])
    return [c for c in split_ids(cfg, split) if (d / c / "video.mp4").exists() and (d / c / "audio.wav").exists()]


def clip_dir(cfg: dict, clip: str) -> Path:
    return Path(cfg["clips_dir"]) / clip


def labels_of(key: AnswerKey, clip: str) -> pd.DataFrame:
    """One row per labeled class: modality code, A, V, off-screen."""
    rows = key._by_clip[clip]
    out = pd.DataFrame({
        "class": rows["label"].values,
        "modality": rows["modality"].values,
        "A": rows["modality"].str.contains("A").values,
        "V": rows["modality"].str.contains("V").values,
    })
    out["off_screen"] = out["A"] & ~out["V"]
    return out.sort_values(["off_screen", "class"], ascending=[False, True]).reset_index(drop=True)


def flags_of(key: AnswerKey, clip: str) -> dict[str, bool]:
    rows = key._by_clip[clip]
    return {k: bool(rows[k].iloc[0]) for k in ("background_music", "voice_over", "static_image")}


def overview(key: AnswerKey, clips: list[str]) -> pd.DataFrame:
    rows = []
    for c in clips:
        lab = labels_of(key, c)
        rows.append({
            "clip": c,
            "off-screen (A only)": ", ".join(lab["class"][lab["modality"] == "A"]),
            "on-screen (AV)": ", ".join(lab["class"][lab["modality"] == "AV"]),
            "silent (V only)": ", ".join(lab["class"][lab["modality"] == "V"]),
            "original VGGSound label": key.original.get(c, ""),
            **{k: "yes" if v else "" for k, v in flags_of(key, c).items()},
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- encoder

class ZeroShot:
    """PE-AV on local clips with an on-disk cache, plus v0 zero-shot scores for the 309 classes.

    A_c = sigmoid(audio_emb · text_audio(c) * scale + bias); V_c the same with video. Prompts: the mean over
    the templates used for the cluster extraction ("{}", "the sound of {}", "a video of {}").
    """

    TEMPLATES = ["{}", "the sound of {}", "a video of {}"]

    def __init__(self, cfg: dict, classes: list[str], model_dir: str | Path, dtype=None, vision_chunk: int = 16,
                 fps: int = FPS, cache_root: str | Path = "data/cache", lazy: bool = False, amp: bool = False):
        """lazy=True loads PE-AV only when a clip (or the class prompts) is not in the cache yet.
        amp=True: float32 weights with bf16 autocast, exactly like the cluster's extraction (use it when the tokens
        feed a trained decoder; float16 alone shifts its logits). Slower and ~9 GB of weights."""
        from v2a_offscreen.encoders.pe_av import best_device

        self.device = best_device()
        self.amp = amp
        self.dtype = torch.float32 if amp else dtype or (torch.float16 if self.device.type == "mps" else torch.float32)
        self.model_dir, self.vision_chunk = Path(model_dir), vision_chunk
        self._enc, self.load_seconds = None, 0.0
        self.cfg, self.classes, self.fps = cfg, classes, fps
        precision = "bf16amp" if amp else str(self.dtype).split(".")[-1]
        self.cache = Path(cache_root) / f"{self.model_dir.name}_{precision}_{fps}fps"
        self.cache.mkdir(parents=True, exist_ok=True)
        if not lazy:
            _ = self.enc
        self.params = self._params()
        self.text = self._text()

    @property
    def enc(self):
        """The PE-AV wrapper, loaded on first use (~1 min)."""
        if self._enc is None:
            from v2a_offscreen.encoders.pe_av import PEAV

            t0 = time.time()
            self._enc = PEAV(str(self.model_dir), device=str(self.device), dtype=self.dtype,
                             vision_chunk=self.vision_chunk, amp=self.amp)
            self.load_seconds = time.time() - t0
        return self._enc

    def _params(self) -> dict[str, float]:
        import json

        path = self.cache / "logit_params.json"
        if path.exists():
            return json.loads(path.read_text())
        params = self.enc.logit_params()
        path.write_text(json.dumps(params, indent=1))
        return params

    def _text(self) -> dict[str, np.ndarray]:
        path = self.cache / "text.npz"
        if path.exists():
            with np.load(path) as f:
                return {k: f[k] for k in f.files}
        prompts = [t.format(c) for t in self.TEMPLATES for c in self.classes]
        raw = self.enc.encode_text(prompts)
        text = {k: v.reshape(len(self.TEMPLATES), len(self.classes), -1).mean(0) for k, v in raw.items()}
        np.savez(path, **text)
        return text

    def encode(self, clip: str) -> dict[str, np.ndarray]:
        """Encoder outputs for one clip (cached). Adds 'seconds' (0 when cached), 'real_frames', 'real_samples'."""
        d = clip_dir(self.cfg, clip)
        return self.encode_files(clip, d / "video.mp4", d / "audio.wav")

    def encode_files(self, name: str, video: str | Path, audio: str | Path | None = None) -> dict[str, np.ndarray]:
        """encode() for any video file (its first 10 s), cached under `name`. Audio: the video's own audio track
        unless a separate file is given."""
        path = self.cache / f"{name}.npz"
        if path.exists():
            with np.load(path) as f:
                out = {k: f[k] for k in f.files}
            out["seconds"] = np.array(0.0)
            return out
        wav, real_samples = load_audio(audio or video)
        frames, real_frames = load_frames(video, fps=self.fps)
        t0 = time.time()
        res = self.enc.encode_clips(torch.from_numpy(wav)[None], torch.from_numpy(frames)[None],
                                    torch.tensor([real_samples]), torch.tensor([real_frames]))
        if self.enc.device.type == "mps":
            torch.mps.synchronize()
        out = {k: v[0] for k, v in res.items()}
        out["real_samples"], out["real_frames"] = np.array(real_samples), np.array(real_frames)
        np.savez(path, **{k: v.astype(np.float16) if v.ndim == 2 else v for k, v in out.items()})
        out["seconds"] = np.array(time.time() - t0)
        return out

    def logits(self, enc: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Raw v0 logits z = emb · text · scale + bias for the 309 classes: (z_a, z_v), each (309,)."""
        from v2a_offscreen.encoders.pe_av import match_logits

        p = self.params
        a = match_logits(enc["audio_emb"][None], self.text["text_audio"], p["audio_text_scale"],
                         p["audio_text_bias"])[0]
        v = match_logits(enc["video_emb"][None], self.text["text_video"], p["video_text_scale"],
                         p["video_text_bias"])[0]
        return a, v

    def scores(self, enc: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """v0 probabilities sigmoid(z): (A, V), each (309,)."""
        z_a, z_v = self.logits(enc)
        return 1.0 / (1.0 + np.exp(-z_a)), 1.0 / (1.0 + np.exp(-z_v))

    def table(self, prob_a: np.ndarray, prob_v: np.ndarray, truth: pd.DataFrame, top: int = 15) -> pd.DataFrame:
        """Classes ranked by A, with V, the off-screen score A*(1-V), ranks, and the answer key."""
        kind = dict(zip(truth["class"], truth["modality"]))
        off = prob_a * (1 - prob_v)
        df = pd.DataFrame({"class": self.classes, "A": prob_a, "V": prob_v, "A*(1-V)": off,
                           "answer key": [kind.get(c, "") for c in self.classes]})
        df["rank by A"] = df["A"].rank(ascending=False, method="first").astype(int)
        df["rank by V"] = df["V"].rank(ascending=False, method="first").astype(int)
        shown = df[(df["rank by A"] <= top) | (df["answer key"] != "")]
        return shown.sort_values("A", ascending=False).reset_index(drop=True).round(4)
