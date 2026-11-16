"""Shared helpers for Stage 1 evaluation runs (v0 and v1): answer key, slices, summary tables."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from v2a_offscreen.data.vggsounder import META_COLUMNS, build_av_targets, load_classes, load_labels
from v2a_offscreen.eval.metrics import per_class_ap


class AnswerKey:
    """VGGSounder targets (N, C, 2), meta-flag slices and original VGGSound labels for a list of clips."""

    def __init__(self, cfg: dict):
        labels_dir = Path(cfg["labels_dir"])
        self.classes = load_classes(labels_dir / cfg["classes_csv"])
        self.df = load_labels(labels_dir / cfg["labels_csv"])
        self._by_clip = dict(tuple(self.df.groupby("video_id")))
        hf = pd.read_csv(labels_dir / "hf_metadata.csv")
        self.original = dict(zip(hf["file_name"].str.split("/").str[1], hf["text"]))

    def targets(self, clips: list[str]) -> np.ndarray:
        return np.stack([build_av_targets(self._by_clip[c], self.classes) for c in clips])

    def slices(self, clips: list[str]) -> dict[str, np.ndarray]:
        flags = {k: np.array([bool(self._by_clip[c][k].iloc[0]) for c in clips]) for k in META_COLUMNS}
        flags["no_flags"] = ~np.any(np.stack(list(flags.values())), axis=0)
        return flags

    def original_label_index(self, clips: list[str]) -> np.ndarray:
        index = {name: i for i, name in enumerate(self.classes)}
        return np.array([index.get(self.original.get(c, ""), -1) for c in clips])


def split_ids(cfg: dict, split: str) -> list[str]:
    """Clip ids of a split, minus the clips excluded for media problems (data/splits/exclude.csv)."""
    ids = Path(cfg["split_dir"], f"{split}.txt").read_text().split()
    exclude = Path(cfg.get("exclude", ""))
    if cfg.get("exclude") and exclude.exists():
        drop = set(pd.read_csv(exclude)["video_id"])
        ids = [c for c in ids if c not in drop]
    return ids


def per_class_table(classes: list[str], prob_a: np.ndarray, prob_v: np.ndarray, targets: np.ndarray) -> pd.DataFrame:
    a_true, v_true = targets[..., 0] > 0.5, targets[..., 1] > 0.5
    off = a_true & ~v_true
    ap_off = np.full(len(classes), np.nan)
    for c in range(len(classes)):
        m = a_true[:, c]
        if 0 < off[m, c].sum() < m.sum():
            from sklearn.metrics import average_precision_score

            ap_off[c] = average_precision_score(off[m, c], 1 - prob_v[m, c])
    return pd.DataFrame(
        {
            "class": classes,
            "ap_a": per_class_ap(a_true, prob_a),
            "ap_v": per_class_ap(v_true, prob_v),
            "offscreen_ap_given_audible": ap_off,
            "n_audible": a_true.sum(0),
            "n_visible": v_true.sum(0),
            "n_offscreen": off.sum(0),
        }
    ).round(4)


def metrics_table(rows: dict[str, dict[str, float]], keys: list[str]) -> list[str]:
    """Markdown table: one row per run/variant, one column per metric key."""
    lines = ["| | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for name, m in rows.items():
        cells = [f"{m[k]:.3f}" if isinstance(m.get(k), float) else str(m.get(k, "")) for k in keys]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


MAIN_KEYS = [
    "map_a", "map_v", "offscreen_ap", "offscreen_ap_given_audible", "clip_offscreen_ap",
    "best_f1_f1", "best_f1_precision", "best_f1_recall",
]
SLICE_KEYS = [
    "offscreen_ap[voice_over]", "offscreen_ap[background_music]", "offscreen_ap[static_image]",
    "offscreen_ap[no_flags]",
]
