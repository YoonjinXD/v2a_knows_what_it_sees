"""Report final test metrics for a frozen DAC-VAE + PE-Core Stage 1 checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
import yaml

from v2a_offscreen.calibration import sigmoid
from v2a_offscreen.data.embeddings import EmbeddingStore
from v2a_offscreen.eval.metrics import offscreen_targets, summarize_offscreen, validation_threshold
from v2a_offscreen.eval.report import AnswerKey, load_validation_logits, split_ids
from v2a_offscreen.models.offscreen_mlp import OffscreenMLP
from v2a_offscreen.models.stage1 import load_stage1
from v2a_offscreen.training.train import load_lengths, load_tokens, pick_device, predict_logits


def validate_test_cache(store: EmbeddingStore, reference: Path, test_ids: list[str]) -> None:
    reference_meta = yaml.safe_load((reference / "meta.yaml").read_text())
    if reference_meta.get("format") != "dacvae-pe-core-v1" or reference_meta.get("split") != "train-val":
        raise ValueError("The reference must be the original DAC-VAE + PE-Core train/val cache.")
    match_keys = ("format", "dataset_revision", "clip_seconds", "dtype", "audio", "video")
    mismatched = [key for key in match_keys if store.meta.get(key) != reference_meta[key]]
    if mismatched:
        raise ValueError(f"Test and reference encoder settings differ: {', '.join(mismatched)}")
    expected_hash = hashlib.sha256("\n".join(test_ids).encode()).hexdigest()
    if (store.meta.get("split") != "test" or store.meta.get("clip_ids_sha256") != expected_hash
            or store.ids != sorted(test_ids)):
        raise ValueError("The cache must contain every eligible clip in the pinned test split.")


def team_validation(metrics_dir, data_cfg, classes, epoch):
    summary = json.loads((metrics_dir / "eval.json").read_text())
    if summary.get("offscreen") != "head" or summary.get("epoch") != epoch:
        raise ValueError("The validation thresholds must come from the selected three-head checkpoint.")
    if classes != pd.read_csv(metrics_dir / "per_class.csv")["class"].tolist():
        raise ValueError("The run's class order does not match the answer key.")
    with np.load(metrics_dir / "val_logits.npz", allow_pickle=False) as saved:
        clips = saved["clips"].astype(str).tolist()
        logits = tuple(saved[key] for key in ("z_a", "z_v", "z_off"))
    if sorted(clips) != sorted(split_ids(data_cfg, "val")) or any(
        array.shape != (len(clips), len(classes)) or not np.isfinite(array).all() for array in logits
    ):
        raise ValueError("Expected finite logits for every clip in the pinned validation split.")
    return clips, logits, float(summary["t_o"]), float(summary["t_o_product"])


def predict_team(args, test_ids, device, amp):
    # Both implementations use the same package name but have different checkpoint layouts.
    script = Path(__file__).with_name("predict_team_stage1_test.py").resolve()
    with TemporaryDirectory(prefix="v2a-team-test-") as tmp:
        ids_path, output = Path(tmp) / "ids.txt", Path(tmp) / "logits.npz"
        ids_path.write_text("\n".join(test_ids) + "\n")
        command = [
            sys.executable, str(script), "--run-dir", str(args.run_dir.resolve()),
            "--test-cache", str(args.test_cache.resolve()), "--clip-ids", str(ids_path),
            "--device", str(device), "--batch-size", str(args.batch_size or 64), "--out", str(output),
        ]
        if amp:
            command.append("--bf16")
        subprocess.run(command, env={**os.environ, "PYTHONPATH": str(args.team_source.resolve() / "src")}, check=True)
        with np.load(output, allow_pickle=False) as saved:
            return tuple(saved[key] for key in ("a", "v", "off"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--test-cache", type=Path, required=True)
    parser.add_argument("--reference-cache", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, default=Path("configs/data/vggsound.yaml"))
    head = parser.add_mutually_exclusive_group()
    head.add_argument("--offscreen-mlp", type=Path, help="Evaluate a fitted residual MLP head.pt alongside the product rule")
    head.add_argument("--team-source", type=Path, help="Packaged team_r5 source for the three-head checkpoint")
    parser.add_argument("--batch-size", type=int, help="Override the test inference batch size")
    parser.add_argument("--save-test-logits", action="store_true", help="Save three-head predictions for notebook 06")
    parser.add_argument("--out", type=Path, help="Override the test report path under the run's metrics directory")
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.save_test_logits and args.team_source is None:
        parser.error("--save-test-logits requires --team-source")

    data_cfg = yaml.safe_load(args.data_config.read_text())
    key = AnswerKey(data_cfg)
    metrics_dir = args.run_dir / "metrics"
    run = json.loads((metrics_dir / "run.json").read_text())
    epoch = run["best_epoch"]
    val_score = None
    baseline_threshold = None
    if args.team_source is not None:
        val_ids, (val_z_a, val_z_v, val_z_off), threshold, baseline_threshold = team_validation(
            metrics_dir, data_cfg, key.classes, epoch,
        )
        val_score = sigmoid(val_z_off)
    else:
        val_ids, val_z_a, val_z_v = load_validation_logits(metrics_dir, data_cfg, key.classes)

    test_ids = split_ids(data_cfg, "test")
    if not test_ids or set(test_ids).intersection(val_ids + split_ids(data_cfg, "train")):
        raise ValueError("The pinned test split must be nonempty and disjoint from train and validation.")
    mlp = None
    if args.offscreen_mlp is not None:
        fitted = torch.load(args.offscreen_mlp, map_location="cpu", weights_only=True)
        logits_hash = hashlib.sha256((metrics_dir / "calib/val_logits.npz").read_bytes()).hexdigest()
        if (fitted["run"] != run["name"] or fitted["checkpoint_epoch"] != run["best_epoch"]
                or fitted["validation_logits_sha256"] != logits_hash):
            raise ValueError("The MLP was fitted on a different run or validation logits file.")
        held_out = np.isin(val_ids, fitted["validation_clips"])
        if not held_out.any() or held_out.all() or held_out.sum() != len(fitted["validation_clips"]):
            raise ValueError("The MLP's held-out validation IDs do not match the current run.")
        val_ids = np.asarray(val_ids)[held_out].tolist()
        val_z_a, val_z_v = val_z_a[held_out], val_z_v[held_out]
        mlp = OffscreenMLP().eval()
        mlp.load_state_dict(fitted["model"])
        val_score = mlp.scores(val_z_a, val_z_v)
        threshold = float(fitted["threshold"])
        baseline_threshold = float(fitted["product_threshold"])

    val_a, val_v = sigmoid(val_z_a), sigmoid(val_z_v)
    val_targets = key.targets(val_ids)
    if baseline_threshold is None:
        threshold = validation_threshold(val_a * (1 - val_v), val_targets)

    store = EmbeddingStore(args.test_cache, tokens_only=True)
    validate_test_cache(store, args.reference_cache, test_ids)
    device = pick_device()
    trained_bf16 = (run.get("autocast_dtype") == "bfloat16" or
                    run["config"].get("training_precision") == "bf16-autocast")
    amp = (trained_bf16 and device.type == "cuda"
           and torch.cuda.is_bf16_supported(including_emulation=False))
    test_score = None
    if args.team_source is not None:
        del store
        z_a, z_v, z_off = predict_team(args, test_ids, device, amp)
        test_score = sigmoid(z_off)
        test_logits = (z_a, z_v, z_off)
    else:
        model, checkpoint = load_stage1(args.run_dir / "checkpoints/best.pt", device)
        cfg = checkpoint["config"]
        if checkpoint["epoch"] != epoch or cfg != run["config"]:
            raise ValueError("The checkpoint and validation run metadata do not match.")
        pool = cfg["pool"]
        audio = load_tokens(store, test_ids, "audio_tokens", pool["audio"])
        video = load_tokens(store, test_ids, "video_tokens", pool["video"])
        audio_len, video_len = load_lengths(store, test_ids, pool, audio.shape[1], video.shape[1])
        batch = {"audio": audio, "video": video, "audio_len": audio_len, "video_len": video_len}
        batch_size = args.batch_size or cfg["train"].get("eval_batch_size", 256)
        z_a, z_v = predict_logits(model, batch, device, batch_size=batch_size, amp=amp)
        test_logits = (z_a, z_v)
    if any(array.shape != (len(test_ids), len(key.classes)) or not np.isfinite(array).all() for array in test_logits):
        raise ValueError("Test inference produced invalid logits.")

    test_a, test_v = sigmoid(z_a), sigmoid(z_v)
    test_targets = key.targets(test_ids)
    if mlp is not None:
        test_score = mlp.scores(z_a, z_v)
    report = {
        "run": run["name"],
        "checkpoint_epoch": epoch,
        "threshold_fit_on": "val",
        "offscreen_threshold": threshold,
        "test_precision": "BF16 autocast" if amp else "FP32",
        "validation": summarize_offscreen(val_a, val_v, val_targets, threshold, score=val_score),
        "test": summarize_offscreen(test_a, test_v, test_targets, threshold, score=test_score),
    }
    filename = "test_eval.json"
    if baseline_threshold is not None:
        is_team = args.team_source is not None
        filename = "test_eval_query.json" if is_team else "test_eval_mlp.json"
        report.update(
            offscreen_head="query_decoder" if is_team else "residual_mlp",
            threshold_fit_on_split="full validation split" if is_team else "held-out validation videos",
            product_baseline={
                "offscreen_threshold": baseline_threshold,
                "validation": summarize_offscreen(val_a, val_v, val_targets, baseline_threshold),
                "test": summarize_offscreen(test_a, test_v, test_targets, baseline_threshold),
            },
        )
    output = args.out or metrics_dir / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.save_test_logits:
        logits_path = output.with_name("test_logits_query.npz")
        validation_summary = json.loads((metrics_dir / "eval.json").read_text())
        with TemporaryDirectory(prefix=".test-logits-", dir=output.parent) as tmp:
            temporary = Path(tmp) / logits_path.name
            np.savez_compressed(
                temporary, clips=np.asarray(test_ids), classes=np.asarray(key.classes),
                run=run["name"], checkpoint_epoch=epoch, split="test",
                z_a=z_a, z_v=z_v, z_off=z_off, offscreen_targets=offscreen_targets(test_targets),
                t_a=validation_summary["t_a"], t_v=validation_summary["t_v"], t_o=threshold,
            )
            temporary.replace(logits_path)
        print(f"Saved {logits_path}")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {output}")
    print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    main()
