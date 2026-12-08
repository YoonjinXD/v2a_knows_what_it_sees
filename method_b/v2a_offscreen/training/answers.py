"""The A / V answers that v3 reads (docs/v3_design.md): frozen v1 runs' raw logits z_a, z_v per (clip, class).

A training clip must be answered by a model that never trained on it. Otherwise v3 learns from answers that are
tighter than the ones it gets on val (the v1 decoders fit their own training clips 1.4-1.8x more tightly by BCE:
evaluation/results/v3_check/bce_gap.md). Two sources:

  crossfit   k v1 runs, each trained on k - 1 of k train folds (train.py, crossfit.*; pipeline step 9), answer the
             fold they left out: outputs/stage1/<run>/heldout_logits.npz. Together they answer every training clip
             once. Val answers: the mean of the k runs' val logits (evaluation/results/<run>/val_logits.npz).
  insample   the control: one v1 run trained on all of train answers its own training clips
             (answer_split, method_b/scripts/answer_split.py -> outputs/stage1/<run>/train_logits.npz) and val (its
             val_logits.npz).

Test is never answered here.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from v2a_offscreen.eval.metrics import bce
from v2a_offscreen.eval.report import AnswerKey, load_logits, split_ids

OUTPUTS, RESULTS = Path("outputs/stage1"), Path("evaluation/results")
SOURCES = ("crossfit", "insample")


def answer_split(run: str, split: str, data_cfg: dict, log=print) -> Path:
    """Run a trained v1 run's best checkpoint on every clip of a split (train or val, never test) and save the raw
    logits to outputs/stage1/<run>/<split>_logits.npz (clip ids + z_a, z_v and z_off if the run has the learned
    head, float32). Also writes evaluation/results/v3_check/insample_<run>_<split>.json: clip count and BCE per head,
    which for train should match the run's own run.json train_eval."""

    from v2a_offscreen.data.embeddings import EmbeddingStore
    from v2a_offscreen.models.v1 import load_stage1
    from v2a_offscreen.training.common import load_lengths, load_tokens, pick_device
    from v2a_offscreen.training.train_v1 import predict_logits

    if split == "test":
        raise SystemExit("the test split is locked: never answer it")
    t0 = time.time()
    device = pick_device()
    model, ckpt = load_stage1(OUTPUTS / run / "best.pt", device)
    if model.has_extra:
        raise SystemExit(f"{run} reads a second audio encoder; answer_split does not load its tokens")
    cfg = ckpt["config"]
    store = EmbeddingStore(cfg["embeddings"])
    clips = [c for c in split_ids(data_cfg, split) if c in store]
    data = {"audio": load_tokens(store, clips, "audio_tokens", cfg["pool"]["audio"]),
            "video": load_tokens(store, clips, "video_tokens", cfg["pool"]["video"])}
    data["audio_len"], data["video_len"] = load_lengths(store, clips, cfg["pool"], data["audio"].shape[1],
                                                        data["video"].shape[1])
    log(f"{run}: answering {len(clips)} {split} clips on {device} (tokens loaded in {time.time() - t0:.0f}s)")
    z = predict_logits(model, data, device, amp=device.type == "cuda")
    out = OUTPUTS / run / f"{split}_logits.npz"
    np.savez_compressed(out, clips=np.array(clips), **{f"z_{k}": v.astype(np.float32) for k, v in z.items()})

    y = AnswerKey(data_cfg).targets(clips)
    report = {"run": run, "split": split, "epoch": ckpt["epoch"], "clips": len(clips),
              "bce": {"A": bce(z["a"], y[..., 0]), "V": bce(z["v"], y[..., 1])},
              "minutes": round((time.time() - t0) / 60, 2)}
    if "off" in z:
        report["bce"]["off"] = bce(z["off"], y[..., 0] * (1 - y[..., 1]))
    run_json = RESULTS / run / "run.json"
    if split == "train" and run_json.exists():
        report["run_json_train_eval"] = {h: v["bce"] for h, v in json.loads(run_json.read_text())["train_eval"].items()}
    dest = RESULTS / "v3_check" / f"insample_{run}_{split}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=1))
    log(f"wrote {out} and {dest}: BCE " + ", ".join(f"{h} {v:.4f}" for h, v in report["bce"].items()))
    return out


def _load(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return [str(c) for c in f["clips"]], f["z_a"].astype(np.float32), f["z_v"].astype(np.float32)


def answer_files(cfg: dict) -> dict[str, list[Path]]:
    """The files one answers config reads: {"train": [...], "val": [...]}."""
    src = cfg["source"]
    if src == "crossfit":
        runs = list(cfg["crossfit_runs"])
        return {"train": [OUTPUTS / r / "heldout_logits.npz" for r in runs],
                "val": [RESULTS / r / "val_logits.npz" for r in runs]}
    if src == "insample":
        r = cfg["insample_run"]
        return {"train": [OUTPUTS / r / "train_logits.npz"], "val": [RESULTS / r / "val_logits.npz"]}
    raise ValueError(f"answers.source must be one of {SOURCES}, not {src!r}")


def check_answers(cfg: dict) -> list[str]:
    """Missing inputs, as messages (empty = fine)."""
    try:
        files = answer_files(cfg)
    except (KeyError, ValueError) as e:
        return [f"answers: {e}"]
    hint = {"crossfit": "pipeline step 9 (the cross-fit v1 runs)", "insample": "pipeline step 9 (answer_split.py)"}
    return [f"missing {p} ({hint[cfg['source']]}; val logits need a git pull)"
            for ps in files.values() for p in ps if not p.exists()]


def load_answers(cfg: dict, data_cfg: dict, log=print) -> dict[str, dict]:
    """{"train": {"clips", "z_a", "z_v"}, "val": {...}} for an answers config (module docstring). Cross-fit train
    answers must cover each training clip once; val answers of several runs must cover the same clips."""
    files = answer_files(cfg)
    train_clips: list[str] = []
    za, zv = [], []
    for path in files["train"]:
        c, a, v = _load(path)
        train_clips += c
        za.append(a)
        zv.append(v)
    if len(set(train_clips)) != len(train_clips):
        raise SystemExit(f"the cross-fit folds overlap: {len(train_clips) - len(set(train_clips))} train clips are "
                         "answered twice (were the runs trained with the same crossfit.seed and folds?)")
    expected = set(split_ids(data_cfg, "train"))
    if not set(train_clips) <= expected:
        raise SystemExit("some answered training clips are not in the train split")
    if len(train_clips) < len(expected):
        log(f"WARNING: {len(expected) - len(train_clips)} train clips have no answer (not in the embedding store?)")
    train = {"clips": train_clips, "z_a": np.concatenate(za), "z_v": np.concatenate(zv)}

    val_clips, val_a, val_v = None, [], []
    for path in files["val"]:
        c, a, v = load_logits(path)
        if val_clips is not None and c != val_clips:
            raise SystemExit(f"{path} has other val clips than {files['val'][0]}")
        val_clips = c
        val_a.append(a)
        val_v.append(v)
    val = {"clips": val_clips, "z_a": np.mean(val_a, 0).astype(np.float32),
           "z_v": np.mean(val_v, 0).astype(np.float32)}
    log(f"answers ({cfg['source']}): train {len(train_clips)} clips from {len(files['train'])} file(s), "
        f"val {len(val_clips)} clips (mean of {len(files['val'])} run(s))")
    return {"train": train, "val": val}
