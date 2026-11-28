"""Fit the four v0 calibrations on train, tune them on val (phase 3, cluster step 5, after run_v0.py).

    python scripts/fit_calibration.py --embeddings data/embeddings/pe-av-large
    python scripts/fit_calibration.py --embeddings <dir> --limit 300 --name smoke

v0's class logits z = emb · text · scale + bias come from PE-AV's pooled embeddings and the template-mean class
prompts (the same prompts the notebooks use). Each method in src/v2a_offscreen/calibration.py (rank, global,
per_class, clip_norm, plus raw sigmoid(z) for reference) is fitted on the train split, its decision thresholds
are tuned on val (per_class also picks its shrinkage on val), and it is evaluated on val. Test is never read.

Writes results/stage1/v0_calib/<name>/ (small, pushed back; <name> defaults to the encoder dir name):
    meta.json         clips, prompts, logit scales, class names, git commit
    val_logits.npz    val clip ids + raw logits z_a, z_v (float32, ~2 MB): notebook 02 redoes every val figure
                      from these, so changing a plot never needs the cluster
    raw.json, rank.json, global.json, per_class.json, clip_norm.json
                      fitted parameters + thresholds, how the fit went (train), val metrics, sweep, band
    per_class_ap.csv  per-class AP for A and V under each method (val)
    summary.md        one table comparing the methods
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

from v2a_offscreen import calibration as cb
from v2a_offscreen.data.embeddings import EmbeddingStore
from v2a_offscreen.encoders.pe_av import match_logits
from v2a_offscreen.eval.report import AnswerKey, split_ids


def v0_logits(store: EmbeddingStore, clips: list[str], template: str = "mean") -> dict[str, np.ndarray]:
    """Raw v0 logits for A (audio vs text_audio) and V (video vs text_video): {"A": (N, C), "V": (N, C)}."""
    text, p = store.text(), store.meta["logit_params"]
    pick = (lambda a: a.mean(0)) if template == "mean" else (lambda a: a[int(template)])
    return {
        "A": match_logits(store.get("audio_emb", clips), pick(text["text_audio"]), p["audio_text_scale"],
                          p["audio_text_bias"]),
        "V": match_logits(store.get("video_emb", clips), pick(text["text_video"]), p["video_text_scale"],
                          p["video_text_bias"]),
    }


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data/vggsound.yaml")
    parser.add_argument("--embeddings", default="data/embeddings/pe-av-large")
    parser.add_argument("--template", default="mean", help="prompt template index into text.npz, or mean")
    parser.add_argument("--limit", type=int, default=0, help="only the first N clips per split (smoke test)")
    parser.add_argument("--name", default=None, help="results/stage1/v0_calib/<name> (default: encoder name)")
    parser.add_argument("--out", default=None, help="write here instead of results/stage1/v0_calib/<name>")
    args = parser.parse_args()

    t0 = time.time()
    cfg = yaml.safe_load(Path(args.config).read_text())
    store = EmbeddingStore(args.embeddings)
    key = AnswerKey(cfg)
    clips = {s: [c for c in split_ids(cfg, s) if c in store] for s in ("train", "val")}  # never test
    if args.limit:
        clips = {s: c[: args.limit] for s, c in clips.items()}
    data = {}
    for s, ids in clips.items():
        data[s] = {"z": v0_logits(store, ids, args.template), "targets": key.targets(ids)}
    data["val"]["slices"] = key.slices(clips["val"])
    print(f"logits: train {data['train']['z']['A'].shape}, val {data['val']['z']['A'].shape} "
          f"({time.time() - t0:.0f}s)", flush=True)

    out = Path(args.out) if args.out else Path("results/stage1/v0_calib") / (args.name or Path(args.embeddings).name)
    meta = {
        "title": "v0 calibration", "model": f"v0 zero-shot `{Path(args.embeddings).name}`",
        "fit_on": f"the {len(clips['train']):,} train clips", "notebook": "notebooks/02_v0_zero_shot.ipynb",
        "encoder": Path(args.embeddings).name, "embeddings": args.embeddings, "template": args.template,
        "templates": [str(x) for x in store.text()["templates"]], "logit_params": store.meta["logit_params"],
        "git": git_commit(),
    }
    print(cb.write_results(out, data["train"], data["val"], clips["val"], key.classes, meta,
                           log=lambda s: print(s, flush=True)))
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
