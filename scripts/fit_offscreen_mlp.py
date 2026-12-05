"""Fit a residual off-screen MLP from saved A/V logits with the encoder and decoder frozen."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.model_selection import GroupShuffleSplit
from torch.nn import functional as F

from v2a_offscreen.calibration import sigmoid
from v2a_offscreen.data.vggsounder import youtube_id
from v2a_offscreen.eval.metrics import offscreen_targets, summarize_offscreen, validation_threshold
from v2a_offscreen.eval.report import AnswerKey, load_validation_logits
from v2a_offscreen.models.offscreen_mlp import OffscreenMLP


def fit_head(z_a: np.ndarray, z_v: np.ndarray, truth: np.ndarray, epochs: int, seed: int) -> OffscreenMLP:
    z_a = torch.from_numpy(z_a.ravel())
    z_v = torch.from_numpy(z_v.ravel())
    labels = torch.from_numpy(truth.ravel().astype(np.float32))
    if not labels.any() or labels.all():
        raise ValueError("The MLP fit split must contain both off-screen and negative pairs.")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = OffscreenMLP()
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for indices in torch.randperm(len(labels), generator=rng).split(4096):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(head(z_a[indices], z_v[indices]), labels[indices])
            loss.backward()
            optimizer.step()
    return head.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, default=Path("configs/data/vggsound.yaml"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    data_cfg = yaml.safe_load(args.data_config.read_text())
    key = AnswerKey(data_cfg)
    metrics_dir = args.run_dir / "metrics"
    run = json.loads((metrics_dir / "run.json").read_text())
    clips, z_a, z_v = load_validation_logits(metrics_dir, data_cfg, key.classes)
    targets = key.targets(clips)
    groups = [youtube_id(clip) for clip in clips]
    splitter = GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=args.seed)
    fit, held_out = next(splitter.split(clips, groups=groups))
    head = fit_head(z_a[fit], z_v[fit], offscreen_targets(targets[fit]), args.epochs, args.seed)

    p_a, p_v, labels = sigmoid(z_a[held_out]), sigmoid(z_v[held_out]), targets[held_out]
    base_score = p_a * (1 - p_v)
    mlp_score = head.scores(z_a[held_out], z_v[held_out])
    base_threshold = validation_threshold(base_score, labels)
    mlp_threshold = validation_threshold(mlp_score, labels)
    report = {
        "run": run["name"],
        "checkpoint_epoch": run["best_epoch"],
        "seed": args.seed,
        "epochs": args.epochs,
        "fit_clips": len(fit),
        "comparison_clips": len(held_out),
        "threshold_fit_on": "held-out validation videos",
        "product_baseline": {
            "threshold": base_threshold,
            **summarize_offscreen(p_a, p_v, labels, base_threshold),
        },
        "residual_mlp": {
            "threshold": mlp_threshold,
            **summarize_offscreen(p_a, p_v, labels, mlp_threshold, score=mlp_score),
        },
    }
    output = metrics_dir / "offscreen_mlp"
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "head.pt"
    temporary = destination.with_suffix(".pt.tmp")
    torch.save({
        "model": head.state_dict(),
        "run": run["name"],
        "checkpoint_epoch": run["best_epoch"],
        "validation_logits_sha256": hashlib.sha256((metrics_dir / "calib/val_logits.npz").read_bytes()).hexdigest(),
        "threshold": mlp_threshold,
        "product_threshold": base_threshold,
        "validation_clips": [clips[i] for i in held_out],
    }, temporary)
    temporary.replace(destination)
    (output / "validation_eval.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {destination} and {output / 'validation_eval.json'}")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
