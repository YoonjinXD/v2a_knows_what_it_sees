"""Run frozen three-head inference with the packaged team source on PYTHONPATH."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from v2a_offscreen.data.embeddings import EmbeddingStore
from v2a_offscreen.models.stage1 import load_stage1
from v2a_offscreen.training.train import load_lengths, load_tokens, predict_logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--test-cache", type=Path, required=True)
    parser.add_argument("--clip-ids", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    run = json.loads((args.run_dir / "metrics/run.json").read_text())
    device = torch.device(args.device)
    model, checkpoint = load_stage1(args.run_dir / "checkpoints/best.pt", device)
    cfg = checkpoint["config"]
    if checkpoint["epoch"] != run["best_epoch"] or cfg != run["config"] or not model.has_offscreen:
        raise ValueError("Expected the selected three-head checkpoint matching the run metadata.")

    clips = args.clip_ids.read_text().splitlines()
    store = EmbeddingStore(args.test_cache)
    pool = cfg["pool"]
    audio = load_tokens(store, clips, "audio_tokens", pool["audio"])
    video = load_tokens(store, clips, "video_tokens", pool["video"])
    audio_len, video_len = load_lengths(store, clips, pool, audio.shape[1], video.shape[1])
    batch = {"audio": audio, "video": video, "audio_len": audio_len, "video_len": video_len}
    logits = predict_logits(model, batch, device, batch_size=args.batch_size, amp=args.bf16)
    np.savez(args.out, **logits)


if __name__ == "__main__":
    main()
