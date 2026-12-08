"""Download a few TRAIN clips to the laptop for eyeballing and quick tests (step 2 of the workflow).

    python scripts/data/download_samples.py            # ~30 clips -> data/samples/<clip id>/{video.mp4,audio.wav}

Picks clips from data/splits/train.txt only (never val or test), covering the cases that matter
for off-screen detection. Writes data/samples/samples.csv (tracked) with each clip's labels.
Media come from the pinned HF revision, one file per request (~3 MB per clip).
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
import yaml

from v2a_offscreen.data.download import fetch, media_url
from v2a_offscreen.data.vggsounder import load_labels

# (name, how many, rule over one clip's rows)
GROUPS = [
    ("a_only_no_flags", 8, lambda r: (r.modality == "A").any()
     and not r[["voice_over", "background_music", "static_image"]].any(axis=None)),
    ("voice_over", 5, lambda r: r.voice_over.iloc[0]),
    ("background_music", 5, lambda r: r.background_music.iloc[0]),
    ("static_image", 3, lambda r: r.static_image.iloc[0]),
    ("v_only", 3, lambda r: (r.modality == "V").any()),
    ("all_av", 6, lambda r: (r.modality == "AV").all()),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data/vggsound.yaml")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(cfg["samples_dir"])

    df = load_labels(Path(cfg["labels_dir"]) / cfg["labels_csv"])
    train = set(Path(cfg["split_dir"], "train.txt").read_text().split())
    df = df[df["video_id"].isin(train)]
    by_clip = dict(tuple(df.groupby("video_id")))
    rng = random.Random(args.seed)
    order = sorted(by_clip)
    rng.shuffle(order)

    chosen: dict[str, str] = {}
    for name, k, rule in GROUPS:
        picks = [v for v in order if v not in chosen and rule(by_clip[v])][:k]
        chosen.update({v: name for v in picks})

    for i, vid in enumerate(chosen, 1):
        d = out / vid
        d.mkdir(parents=True, exist_ok=True)
        for fname in ("video.mp4", "audio.wav"):
            fetch(media_url(vid, fname), d / fname)
        print(f"[{i}/{len(chosen)}] {vid} ({chosen[vid]})")

    rows = []
    for vid, group in chosen.items():
        r = by_clip[vid]
        rows.append({
            "video_id": vid,
            "picked_for": group,
            "a_only": "; ".join(r.label[r.modality == "A"]),
            "v_only": "; ".join(r.label[r.modality == "V"]),
            "av": "; ".join(r.label[r.modality == "AV"]),
            **{c: bool(r[c].iloc[0]) for c in ["voice_over", "background_music", "static_image"]},
        })
    pd.DataFrame(rows).to_csv(out / "samples.csv", index=False)
    print(f"wrote {len(rows)} clips to {out} and {out / 'samples.csv'}")


if __name__ == "__main__":
    main()
