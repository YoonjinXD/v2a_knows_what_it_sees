"""v1 training on cached audio and video tokens: only the decoders learn (Section 5).

Train on the train split (minus a held-out share of its videos, see `calibration.holdout`), pick the best epoch on
val, never touch test. Writes
  outputs/stage1/<name>/   best.pt, last.pt, config.yaml, tensorboard/                       (git-ignored)
  results/stage1/<name>/   summary.md, run.json, metrics.jsonl (one line per epoch, epoch 0 = untrained),
                           per_class.csv, tracked.npz (logits of a few val clips after every epoch),
                           calib/ (the four calibrations of the best epoch's logits, as for v0)   (small, pushed)
notebooks/03_v1_av_decoders.ipynb reads all of it.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from v2a_offscreen import calibration as cb
from v2a_offscreen.data.embeddings import EmbeddingStore, temporal_pool
from v2a_offscreen.data.splits import holdout_split
from v2a_offscreen.eval.metrics import stage1_metrics
from v2a_offscreen.eval.report import (
    MAIN_KEYS,
    SLICE_KEYS,
    AnswerKey,
    metrics_table,
    per_class_table,
    split_ids,
)
from v2a_offscreen.models.stage1 import Stage1Model
from v2a_offscreen.training.losses import stage1_loss

DEFAULT_TRACK = ["oRLzsvwP-0I_000030"]  # the notebooks' default val clip (wildfire + narrator)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tokens(store: EmbeddingStore, clips: list[str], key: str, pool: int, chunk: int = 256) -> torch.Tensor:
    """Read (N, T, H) float16 tokens into RAM chunk by chunk, pooling in time on the way."""
    first = temporal_pool(store.get(key, clips[:1]).astype(np.float32), pool)
    out = np.empty((len(clips), *first.shape[1:]), dtype=np.float16)
    for i in range(0, len(clips), chunk):
        x = store.get(key, clips[i : i + chunk])
        out[i : i + chunk] = temporal_pool(x.astype(np.float32), pool).astype(np.float16) if pool > 1 else x
    return torch.from_numpy(out)


def token_lengths(lengths: np.ndarray, pool: dict, t_audio: int, t_video: int):
    """(N, 2) real audio tokens / video frames -> real token counts after temporal pooling: two LongTensors."""
    lengths = np.asarray(lengths, dtype=np.int64).reshape(-1, 2)
    la = np.clip(np.ceil(lengths[:, 0] / pool["audio"]), 1, t_audio)
    lv = np.clip(np.ceil(lengths[:, 1] / pool["video"]), 1, t_video)
    return torch.from_numpy(la.astype(np.int64)), torch.from_numpy(lv.astype(np.int64))


def load_lengths(store: EmbeddingStore, clips: list[str], pool: dict, t_audio: int, t_video: int):
    """Real (unpadded) token counts per clip after temporal pooling: two LongTensors (N,)."""
    return token_lengths(store.get("lengths", clips), pool, t_audio, t_video)


def pad_mask(lengths: torch.Tensor, t: int, device) -> torch.Tensor | None:
    """(B,) real lengths -> (B, t) True where padded, or None when nothing in the batch is padded."""
    if bool((lengths >= t).all()):
        return None
    return torch.arange(t, device=device)[None] >= lengths.to(device)[:, None]


def text_queries(store: EmbeddingStore, cfg: dict, classes: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    text = store.text(cfg.get("text_queries_file"))
    if text["classes"].tolist() != classes:
        raise ValueError("The text query class order does not match the VGGSounder labels.")
    pick = (lambda a: a.mean(0)) if cfg["template"] == "mean" else (lambda a: a[int(cfg["template"])])
    if cfg["queries"] == "head":
        qa, qv = pick(text["text_audio"]), pick(text["text_video"])
    elif cfg["queries"] == "cls":
        qa = qv = pick(text["text_cls"])
    else:
        raise ValueError(f"unknown queries {cfg['queries']!r}")
    return torch.from_numpy(np.ascontiguousarray(qa)), torch.from_numpy(np.ascontiguousarray(qv))


@torch.no_grad()
def predict_logits(model, split: dict, device, batch_size=256, amp=False) -> tuple[np.ndarray, np.ndarray]:
    """Raw logits (z_a, z_v), each (N, C) float32, for every clip of a loaded split."""
    model.eval()
    za, zv = [], []
    audio, video = split["audio"], split["video"]
    for i in range(0, len(audio), batch_size):
        sl = slice(i, i + batch_size)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(audio[sl].to(device).float(), video[sl].to(device).float(),
                        pad_mask(split["audio_len"][sl], audio.shape[1], device),
                        pad_mask(split["video_len"][sl], video.shape[1], device))
        za.append(out["audible"].float().cpu().numpy())
        zv.append(out["visible"].float().cpu().numpy())
    return np.concatenate(za), np.concatenate(zv)


def predict(model, split: dict, device, batch_size=256, amp=False) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities sigmoid(z) for every clip of a loaded split."""
    z_a, z_v = predict_logits(model, split, device, batch_size, amp)
    return cb.sigmoid(z_a), cb.sigmoid(z_v)


def tracked_clips(key: AnswerKey, val_clips: list[str], wanted: list[str], extra: int, seed: int = 0) -> list[str]:
    """Val clips whose logits are saved after every epoch: `wanted` (if in val) plus `extra` others that have both
    an off-screen (A) and an on-screen (AV) sound, picked at random but reproducibly."""
    chosen = [c for c in wanted if c in val_clips]
    pool = [c for c in val_clips if c not in chosen and {"A", "AV"} <= set(key._by_clip[c]["modality"])]
    rng = np.random.default_rng(seed)
    chosen += [str(c) for c in rng.choice(pool, size=min(extra, len(pool)), replace=False)] if pool else []
    return chosen


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "?"


def train(cfg: dict, data_cfg: dict, name: str, limit: int = 0, log=print, *, run_dir: Path | None = None) -> dict:
    t_start = time.time()
    tc = cfg["train"]
    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])
    device = pick_device()
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    eval_batch_size = tc.get("eval_batch_size", 256)

    store = EmbeddingStore(cfg["embeddings"], tokens_only=True)
    key = AnswerKey(data_cfg)
    expected = {s: split_ids(data_cfg, s) for s in ("train", "val")}
    splits = {s: [c for c in clips if c in store] for s, clips in expected.items()}
    if cfg.get("require_complete_cache", False):
        missing = {s: len(expected[s]) - len(splits[s]) for s in expected}
        if any(missing.values()):
            raise ValueError(f"The embedding cache is incomplete. Missing clips by split: {missing}.")
    if limit:
        splits = {s: c[:limit] for s, c in splits.items()}
    if not all(splits.values()):
        raise ValueError("The embedding cache must contain clips from both train and val.")
    calib_cfg = cfg.get("calibration", {})
    calibrate = calib_cfg.get("enabled", True)
    holdout = float(calib_cfg.get("holdout", 0.0)) if calibrate else 0.0
    if holdout > 0:  # whole videos, stratified: the calibrations are fit on clips the decoders never see
        labels = {c: set(key._by_clip[c]["label"]) for c in splits["train"]}
        splits["train"], splits["calib"] = holdout_split(labels, holdout, seed=tc["seed"])
    held = " / calibration hold-out {}".format(len(splits["calib"])) if "calib" in splits else ""
    log(f"device {device}; {'BF16 autocast' if amp else 'FP32'}; "
        f"train {len(splits['train'])} / val {len(splits['val'])}{held} clips from {cfg['embeddings']}")

    data = {}
    for s, clips in splits.items():
        data[s] = {
            "audio": load_tokens(store, clips, "audio_tokens", cfg["pool"]["audio"]),
            "video": load_tokens(store, clips, "video_tokens", cfg["pool"]["video"]),
            "targets": torch.from_numpy(key.targets(clips)),
        }
        data[s]["audio_len"], data[s]["video_len"] = load_lengths(
            store, clips, cfg["pool"], data[s]["audio"].shape[1], data[s]["video"].shape[1])
    val_targets = data["val"]["targets"].numpy()
    val_slices = key.slices(splits["val"])
    log(f"loaded tokens in {time.time() - t_start:.0f}s: audio {tuple(data['train']['audio'].shape)}, "
        f"video {tuple(data['train']['video'].shape)}")

    mc = cfg["model"]
    if mc["kind"] == "linear":
        # PooledLinear uses only the class count. Keep the Stage 1 checkpoint buffer layout.
        qa = qv = torch.empty((len(key.classes), 0))
    else:
        qa, qv = text_queries(store, cfg, key.classes)
    model = Stage1Model(
        qa, qv, d_audio=data["train"]["audio"].shape[-1], d_video=data["train"]["video"].shape[-1],
        kind=mc["kind"], d_model=mc["d_model"], layers=mc["layers"], heads=mc["heads"], dropout=mc["dropout"],
        audio_temporal_conv=mc.get("audio_temporal_conv", False),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"model: {mc['kind']}, {n_params / 1e6:.2f}M trainable parameters")

    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    n_train = len(splits["train"])
    steps_per_epoch = math.ceil(n_train / tc["batch_size"])
    total, warmup = tc["epochs"] * steps_per_epoch, tc["warmup_epochs"] * steps_per_epoch
    log_every = max(1, steps_per_epoch // 10)  # ~10 points per epoch on the training-loss curve

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    if run_dir is None:
        out_dir, res_dir = Path("outputs/stage1") / name, Path("results/stage1") / name
    else:
        out_dir, res_dir = run_dir / "checkpoints", run_dir / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    try:
        from torch.utils.tensorboard import SummaryWriter

        tb = SummaryWriter(out_dir / "tensorboard")
    except ImportError:
        tb = None

    track = cfg.get("track", {})
    track_ids = tracked_clips(key, splits["val"], track.get("clips", DEFAULT_TRACK), int(track.get("extra", 0)),
                              seed=tc["seed"])
    track_idx = [splits["val"].index(c) for c in track_ids]
    tracked = {"epoch": [], "z_a": [], "z_v": []}

    def evaluate_val(epoch: int) -> tuple[dict, tuple[np.ndarray, np.ndarray]]:
        z_a, z_v = predict_logits(model, data["val"], device, batch_size=eval_batch_size, amp=amp)
        m = stage1_metrics(cb.sigmoid(z_a), cb.sigmoid(z_v), val_targets, val_slices)
        m.update(epoch=epoch, val_loss_a=cb.bce(z_a, val_targets[..., 0]), val_loss_v=cb.bce(z_v, val_targets[..., 1]))
        m["val_loss"] = m["val_loss_a"] + m["val_loss_v"]
        tracked["epoch"].append(epoch)
        tracked["z_a"].append(z_a[track_idx])
        tracked["z_v"].append(z_v[track_idx])
        return m, (z_a, z_v)

    def save(path: Path, epoch: int, m: dict) -> None:
        temporary = path.with_suffix(".pt.tmp")
        torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "metrics": _plain(m)}, temporary)
        temporary.replace(path)

    m0, _ = evaluate_val(0)  # the untrained decoders: where the curves start
    m0.update(train_loss=None, train_loss_a=None, train_loss_v=None, lr=0.0, epoch_seconds=0.0, steps=[], losses=[])
    history, best = [m0], None
    with open(res_dir / "metrics.jsonl", "w") as f:
        f.write(json.dumps(_plain(m0)) + "\n")
    sel = cfg["select_metric"]
    gen = torch.Generator().manual_seed(tc["seed"])
    step = 0
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        t0, losses, parts, curve, window = time.time(), [], {"audible": [], "visible": []}, [], []
        for idx in torch.randperm(n_train, generator=gen).split(tc["batch_size"]):
            a = data["train"]["audio"][idx].to(device, non_blocking=True).float()
            v = data["train"]["video"][idx].to(device, non_blocking=True).float()
            y = data["train"]["targets"][idx].to(device)
            a_pad = pad_mask(data["train"]["audio_len"][idx], a.shape[1], device)
            v_pad = pad_mask(data["train"]["video_len"][idx], v.shape[1], device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(a, v, a_pad, v_pad)
            loss, head = stage1_loss({k: t.float() for k, t in logits.items()},
                                     {"audible": y[..., 0], "visible": y[..., 1]}, return_parts=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            sched.step()
            step += 1
            losses.append(loss.item())
            window.append(loss.item())
            for k, v_ in head.items():
                parts[k].append(v_)
            if len(window) == log_every:
                curve.append((step, float(np.mean(window))))
                window = []
        if window:
            curve.append((step, float(np.mean(window))))

        m, _ = evaluate_val(epoch)
        m.update(train_loss=float(np.mean(losses)), train_loss_a=float(np.mean(parts["audible"])),
                 train_loss_v=float(np.mean(parts["visible"])), lr=sched.get_last_lr()[0],
                 epoch_seconds=time.time() - t0, steps=[s for s, _ in curve], losses=[x for _, x in curve])
        history.append(m)
        with open(res_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(_plain(m)) + "\n")
        if tb:
            for k, v_ in m.items():
                if isinstance(v_, float) and not math.isnan(v_):
                    tb.add_scalar(k.replace("[", "/").replace("]", ""), v_, epoch)
        improved = best is None or m[sel] > best[sel]
        if improved:
            best = m
            save(out_dir / "best.pt", epoch, m)
        save(out_dir / "last.pt", epoch, m)
        log(f"epoch {epoch:3d} loss {m['train_loss']:.4f} (val {m['val_loss']:.4f}) | val mAP A {m['map_a']:.3f} "
            f"V {m['map_v']:.3f} | off-screen AP {m['offscreen_ap']:.3f} (given audible "
            f"{m['offscreen_ap_given_audible']:.3f}){' *' if improved else ''} [{m['epoch_seconds']:.0f}s]")
    if tb:
        tb.close()
    minutes_training = (time.time() - t_start) / 60

    # The best epoch's logits: val, and the clips the calibrations are fit on (held out, or train itself).
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=True)["model"])
    fit_split = ("calib" if "calib" in data else "train") if calibrate else None
    z_train = predict_logits(model, data["train"], device, batch_size=eval_batch_size, amp=amp)
    z_val = predict_logits(model, data["val"], device, batch_size=eval_batch_size, amp=amp)
    y_train = data["train"]["targets"].numpy()
    train_eval = {  # how the best epoch fits the clips it was trained on (vs held-out and val in the notebook)
        m: {"bce": cb.bce(z, y_train[..., j]), "reliability": cb.reliability(y_train[..., j], cb.sigmoid(z))}
        for j, (m, z) in enumerate(zip(cb.MODALITIES, z_train))}
    per_class_table(key.classes, cb.sigmoid(z_val[0]), cb.sigmoid(z_val[1]), val_targets).to_csv(
        res_dir / "per_class.csv", index=False)
    np.savez_compressed(res_dir / "tracked.npz", clips=np.array(track_ids), epochs=np.array(tracked["epoch"]),
                        best_epoch=np.array(best["epoch"]),
                        z_a=np.stack(tracked["z_a"]).astype(np.float16), z_v=np.stack(tracked["z_v"]).astype(np.float16))

    if fit_split is not None:
        z_fit = (predict_logits(model, data[fit_split], device, batch_size=eval_batch_size, amp=amp)
                 if fit_split == "calib" else z_train)
        fit_on = (f"{len(splits['calib']):,} held-out train clips ({holdout:.0%} of the train videos, never trained on)"
                  if fit_split == "calib" else f"the {len(splits['train']):,} train clips the decoders were trained on")
        log(f"calibrations of epoch {best['epoch']}'s logits, fit on {fit_on}")
        targets_fit = data[fit_split]["targets"].numpy()
        calib_meta = {
            "title": f"{cfg['version']} calibration", "encoder": Path(cfg["embeddings"]).name, "run": name,
            "model": f"{cfg['version']} {mc['kind']} `{name}`, epoch {best['epoch']}", "raw_title": f"{cfg['version']} σ(z)",
            "logits": f"{cfg['version']} decoder logits (best epoch {best['epoch']} by val `{sel}`)", "fit_on": fit_on,
            "notebook": "notebooks/03_v1_av_decoders.ipynb", "git": git_commit(),
        }
        cb.write_results(res_dir / "calib", {"z": {"A": z_fit[0], "V": z_fit[1]}, "targets": targets_fit},
                         {"z": {"A": z_val[0], "V": z_val[1]}, "targets": val_targets, "slices": val_slices},
                         splits["val"], key.classes, calib_meta, log=lambda s: None,
                         strengths=tuple(calib_cfg.get("strengths", cb.STRENGTHS)))

    seconds = time.time() - t_start
    run = {
        "name": name, "version": cfg["version"], "config": cfg, "trainable_params": n_params,
        "params_by_module": {n: sum(p.numel() for p in mod.parameters())
                             for n, mod in model.named_children()},
        "clips": {s: len(c) for s, c in splits.items()}, "calibration_fit_on": fit_split,
        "steps_per_epoch": steps_per_epoch, "best_epoch": best["epoch"], "select_metric": sel,
        "device": str(device) if device.type != "cuda" else torch.cuda.get_device_name(0),
        "autocast_dtype": "bfloat16" if amp else None,
        "minutes_training": round(minutes_training, 2), "minutes_total": round(seconds / 60, 2),
        "tracked_clips": track_ids, "git": git_commit(),
        "tokens": {"audio": list(data["train"]["audio"].shape[1:]), "video": list(data["train"]["video"].shape[1:]),
                   "queries": list(qa.shape)},
        "train_eval": train_eval,
    }
    (res_dir / "run.json").write_text(json.dumps(_plain(run), indent=1))
    write_summary(res_dir, name, cfg, best, history, n_params, seconds, run["clips"])
    return best


def write_summary(res_dir, name, cfg, best, history, n_params, seconds, clips: dict) -> None:
    rows = {f"{name} (epoch {best['epoch']})": best}
    v0 = Path("results/stage1/v0") / Path(cfg["embeddings"]).name / "metrics.json"
    if v0.exists():
        v0m = json.loads(v0.read_text())
        b = max(v0m, key=lambda k: v0m[k]["offscreen_ap"])
        rows[f"v0 zero-shot ({b})"] = v0m[b]

    def f4(x):
        return "–" if x is None else f"{x:.4f}"

    curve = ["| epoch | train loss | val loss | mAP A | mAP V | off-screen AP | given audible |",
             "|---|---|---|---|---|---|---|"]
    curve += [f"| {m['epoch']} | {f4(m['train_loss'])} | {f4(m['val_loss'])} | {m['map_a']:.3f} | {m['map_v']:.3f} | "
              f"{m['offscreen_ap']:.3f} | {m['offscreen_ap_given_audible']:.3f} |" for m in history]
    held = f" / calibration hold-out {clips['calib']:,}" if "calib" in clips else ""
    lines = [
        f"# Stage 1 {cfg['version']}: {name}",
        "",
        (f"Train {clips['train']:,} / val {clips['val']:,}{held} clips; {n_params / 1e6:.2f}M trainable parameters; "
        f"{seconds / 60:.1f} min. Best epoch by val `{cfg['select_metric']}`. Thresholds for best F1 are tuned on "
        "val, so treat them as optimistic."),
        "",
        "## Best epoch (val)",
        "",
        *metrics_table(rows, MAIN_KEYS),
        "",
        *metrics_table(rows, SLICE_KEYS),
        "",
        (f"Best-F1 thresholds: A ≥ {best['best_f1_audible_threshold']:.2f}, V < {best['best_f1_visible_threshold']:.2f}. "
        "Per-class AP: `per_class.csv`. Every epoch: `metrics.jsonl`. The four calibrations of these logits (rank, "
        "global Platt, per-class Platt, clip z-score + Platt): [calib/summary.md](calib/summary.md). Figures: "
        "`notebooks/03_v1_av_decoders.ipynb`."),
        "",
        "## Learning curve (epoch 0 = untrained)",
        "",
        *curve,
        "",
        "## Config",
        "",
        "```yaml",
        yaml.safe_dump(cfg, sort_keys=False).strip(),
        "```",
        "",
    ]
    (res_dir / "summary.md").write_text("\n".join(lines))


def _plain(x):
    """Python floats / ints / lists only (json and torch.load(weights_only=True) both want that)."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x
