"""Stage 1 on one clip: PE-AV encoder outputs -> logits of one or more trained runs -> off-screen calls.

Used by method_b/notebooks/pe-av/inference_final_pipeline.ipynb. Several runs (e.g. the two seeds of the best
setting) are combined by averaging their logits; the thresholds are then tuned on val for that average, from the runs'
saved val logits (evaluation/results/<run>/val_logits.npz), the same way evaluation/evaluate.py tunes them for
a single run.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from v2a_offscreen.data.embeddings import temporal_pool
from v2a_offscreen.eval.metrics import evaluate, sigmoid
from v2a_offscreen.eval.report import load_logits, load_off_logits
from v2a_offscreen.inference.decision import NAMES, decide, score
from v2a_offscreen.models.v1 import load_stage1
from v2a_offscreen.training.common import pad_mask, token_lengths

AUDIO_SAMPLES_PER_TOKEN = 1920  # 48 kHz / 25 tokens per second


def media_name(path: str | Path) -> str:
    """A cache name for any media file: its stem plus a short hash of its path, size and modification time."""
    p = Path(path).resolve()
    st = p.stat()
    h = hashlib.sha1(f"{p}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:8]
    return f"file_{p.stem}_{h}"


class Predictor:
    """One or more trained Stage 1 runs, their logits averaged, with thresholds tuned on val for that average."""

    def __init__(self, runs: list[str], key, outputs_dir: str | Path = "outputs/stage1",
                 results_dir: str | Path = "evaluation/results", device: str = "cpu"):
        if not runs:
            raise ValueError("no runs given")
        self.runs, self.device, self.models, self.epochs = list(runs), device, [], []
        for run in self.runs:
            path = Path(outputs_dir) / run / "best.pt"
            if not path.exists():
                raise FileNotFoundError(f"{path} is not here: train the run or copy its best.pt here")
            model, ckpt = load_stage1(path, device)
            if model.has_extra:
                raise ValueError(f"{run} reads a second audio encoder (audio_extra); this predictor feeds PE-AV only")
            self.models.append((model, ckpt["config"]["pool"]))
            self.epochs.append(ckpt["epoch"])
        heads = {m.has_offscreen for m, _ in self.models}
        if len(heads) > 1:
            raise ValueError("mix of runs with and without the learned off-screen head; average like with like")
        self.has_head = heads.pop()

        # the saved val logits of the same checkpoints -> the thresholds of their average
        saved = [load_logits(Path(results_dir) / r / "val_logits.npz") for r in self.runs]
        clips = saved[0][0]
        if any(s[0] != clips for s in saved):
            raise ValueError("the runs' val logits cover different clips")
        self.val_clips = clips
        self.val_z = {"a": np.mean([s[1] for s in saved], 0), "v": np.mean([s[2] for s in saved], 0),
                      "off": (np.mean([load_off_logits(Path(results_dir) / r / "val_logits.npz") for r in self.runs], 0)
                              if self.has_head else None)}
        self.val_targets = key.targets(clips)
        self.val = evaluate(self.val_z["a"], self.val_z["v"], self.val_targets, z_off=self.val_z["off"])
        self.t_a, self.t_v, self.t_o = self.val["t_a"], self.val["t_v"], self.val["t_o"]

    @torch.no_grad()
    def logits(self, enc: dict[str, np.ndarray]) -> dict[str, np.ndarray | None]:
        """One clip's encoder outputs (explore.ZeroShot.encode) -> averaged logits (309,) "a", "v", "off"."""
        real = np.array([[np.ceil(float(enc["real_samples"]) / AUDIO_SAMPLES_PER_TOKEN), float(enc["real_frames"])]])
        outs = []
        for model, pool in self.models:
            a = torch.from_numpy(temporal_pool(enc["audio_tokens"].astype(np.float32)[None], pool["audio"]))
            v = torch.from_numpy(temporal_pool(enc["video_tokens"].astype(np.float32)[None], pool["video"]))
            la, lv = token_lengths(real, pool, a.shape[1], v.shape[1])
            o = model(a.to(self.device), v.to(self.device), pad_mask(la, a.shape[1], self.device),
                      pad_mask(lv, v.shape[1], self.device))
            outs.append({k: t[0].double().cpu().numpy() for k, t in o.items()})
        z = {"a": np.mean([o["audible"] for o in outs], 0), "v": np.mean([o["visible"] for o in outs], 0)}
        z["off"] = np.mean([o["offscreen"] for o in outs], 0) if self.has_head else None
        return z

    def calls(self, z: dict) -> np.ndarray:
        """Decision codes (inference/decision.py) for one clip's logits, in class order."""
        return decide(z["a"], z["v"], self.t_o, self.t_a, z_off=z["off"])

    def table(self, z: dict, classes: list[str]) -> pd.DataFrame:
        """All 309 classes: A = σ(z_A), V = σ(z_V), the off-screen score O and the call, sorted by O."""
        o = score(z["a"], z["v"], z_off=z["off"])
        calls = self.calls(z)
        df = pd.DataFrame({"class": classes, "A (heard)": sigmoid(z["a"]), "V (seen)": sigmoid(z["v"]),
                           "O (off-screen score)": o, "call": [NAMES[c] for c in calls]})
        return df.sort_values("O (off-screen score)", ascending=False).reset_index(drop=True)

    def saved_val_logits(self, clip: str) -> dict[str, np.ndarray | None] | None:
        """The saved averaged logits for a val clip (to check this machine's run against), or None."""
        if clip not in self.val_clips:
            return None
        i = self.val_clips.index(clip)
        return {k: None if v is None else v[i] for k, v in self.val_z.items()}

    def val_counts(self) -> pd.DataFrame:
        """Per val clip, the off-screen calls at t_O against the answer key over its 309 classes: correct (TP),
        false alarms (FP), missed (FN). Summed over clips they give precision / recall / F1 off of `self.val`."""
        o = score(self.val_z["a"], self.val_z["v"], z_off=self.val_z["off"])
        called = o >= self.t_o
        true = (self.val_targets[..., 0] > 0.5) & (self.val_targets[..., 1] < 0.5)
        return pd.DataFrame({"correct": (called & true).sum(1), "false alarm": (called & ~true).sum(1),
                             "missed": (~called & true).sum(1)}, index=self.val_clips)


def outcomes(table: pd.DataFrame) -> pd.DataFrame:
    """A table from Predictor.table with an "answer key" column (A / AV / V / "") -> the classes that matter, each
    with its outcome: correct (off-screen, called off-screen), false alarm (called off-screen, but not off-screen
    in the answer key), missed (off-screen in the answer key, not called), or fine (an on-screen / silent label
    that was rightly not called off-screen). "why" says what the model thought instead."""
    true = table["answer key"].eq("A")
    called = table["call"].eq("off_screen")
    keep = true | called | table["answer key"].ne("")
    t = table[keep].copy()
    t["outcome"] = np.select([true[keep] & called[keep], called[keep], true[keep]],
                             ["correct", "false alarm", "missed"], "fine")
    labels = {"A": "off-screen in the key", "AV": "on-screen in the key", "V": "seen but silent in the key",
              "": "not in the key"}
    model = {"off_screen": "called off-screen", "on_screen": "heard and judged visible", "absent": "judged not heard"}
    t["why"] = [f"{labels[k]}; {model[c]}" for k, c in zip(t["answer key"], t["call"])]
    return t
