"""VGGSounder labels: the answer key for the A and V columns (Section 5).

One CSV row per (clip, label) with `modality` in {A, V, AV}:
  A  = audible only   -> A=1, V=0   (candidate off-screen sound)
  V  = visible only   -> A=0, V=1
  AV = both           -> A=1, V=1
Classes not listed for a clip get A=0, V=0.

Clip ids look like `<11-char YouTube id>_<start second, 6 digits>`. Several clips can come
from the same YouTube video, so splits must group by `youtube_id`, not by clip id.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

META_COLUMNS = ["background_music", "static_image", "voice_over"]


def load_classes(path: str | Path) -> list[str]:
    """classes.csv (index, mid, display_name) -> the 309 names in index order."""
    df = pd.read_csv(path).sort_values("index")
    names = df["display_name"].tolist()
    if len(names) != 309 or len(set(names)) != 309:
        raise ValueError(f"expected 309 unique classes in {path}, got {len(names)}")
    return names


def youtube_id(clip_id: str) -> str:
    return clip_id[:11]


def load_labels(path: str | Path) -> pd.DataFrame:
    """Label CSV -> DataFrame with an added `youtube_id` column."""
    df = pd.read_csv(path)
    expected = {"video_id", "label", "modality", *META_COLUMNS}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    bad = set(df["modality"]) - {"A", "V", "AV"}
    if bad:
        raise ValueError(f"unknown modality codes {sorted(bad)} in {path}")
    df["youtube_id"] = df["video_id"].str[:11]
    return df


def build_av_targets(clip_rows: pd.DataFrame, class_names: list[str]) -> np.ndarray:
    """Rows of ONE clip -> float32 array (num_classes, 2) holding (A, V) in {0, 1}."""
    index = {name: i for i, name in enumerate(class_names)}
    targets = np.zeros((len(class_names), 2), dtype=np.float32)
    for label, modality in zip(clip_rows["label"], clip_rows["modality"]):
        i = index[label]
        targets[i, 0] = float("A" in modality)
        targets[i, 1] = float("V" in modality)
    return targets
