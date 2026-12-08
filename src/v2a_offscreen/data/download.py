"""Clip media from the pinned Hugging Face mirror of VGGSound (11hu83/vggsound at a fixed revision)."""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

HF_BASE = "https://huggingface.co/datasets/11hu83/vggsound/resolve/dc7815aa65132c48f070686e0004180f03b5abcf"
MEDIA_FILES = {"video.mp4": "video", "audio.wav": "audio"}  # file name -> folder in the mirror


def media_url(clip: str, name: str) -> str:
    """URL of one clip's video.mp4 or audio.wav."""
    return f"{HF_BASE}/{MEDIA_FILES[name]}/{clip}/{name}"


def fetch(url: str, dest: Path, retries: int = 3) -> int:
    """Download url to dest unless it is already complete. Returns bytes downloaded."""
    if dest.exists() and dest.stat().st_size > 0:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                expected = int(r.headers.get("Content-Length", -1))
                data = r.read()
            if expected >= 0 and len(data) != expected:
                raise OSError(f"short read {len(data)}/{expected}")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            return len(data)
        except OSError:
            if attempt == retries - 1:
                raise
    return 0
