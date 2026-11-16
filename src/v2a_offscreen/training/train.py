"""v1 training on cached PE-AV embeddings: only the decoders learn (Section 5).

Train on the train split, pick the best epoch on val, never touch test. Writes
  outputs/stage1/<name>/        best.pt, last.pt, config.yaml, tensorboard/   (git-ignored)
  results/stage1/<name>/        summary.md, metrics.jsonl, per_class.csv      (small, pushed back)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from v2a_offscreen.data.embeddings import EmbeddingStore, temporal_pool
from v2a_offscreen.eval.metrics import stage1_metrics
from v2a_offscreen.eval.report import MAIN_KEYS, SLICE_KEYS, AnswerKey, metrics_table, per_class_table, split_ids
from v2a_offscreen.models.stage1 import Stage1Model
from v2a_offscreen.training.losses import stage1_loss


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


def load_lengths(store: EmbeddingStore, clips: list[str], pool: dict, t_audio: int, t_video: int):
    """Real (unpadded) token counts per clip after temporal pooling: two LongTensors (N,)."""
    lengths = store.get("lengths", clips).astype(np.int64)
    la = np.clip(np.ceil(lengths[:, 0] / pool["audio"]), 1, t_audio)
    lv = np.clip(np.ceil(lengths[:, 1] / pool["video"]), 1, t_video)
    return torch.from_numpy(la.astype(np.int64)), torch.from_numpy(lv.astype(np.int64))


def pad_mask(lengths: torch.Tensor, t: int, device) -> torch.Tensor | None:
    """(B,) real lengths -> (B, t) True where padded, or None when nothing in the batch is padded."""
    if bool((lengths >= t).all()):
        return None
    return torch.arange(t, device=device)[None] >= lengths.to(device)[:, None]


def text_queries(store: EmbeddingStore, cfg: dict) -> tuple[torch.Tensor, torch.Tensor]:
    text = store.text()
    pick = (lambda a: a.mean(0)) if cfg["template"] == "mean" else (lambda a: a[int(cfg["template"])])
    if cfg["queries"] == "head":
        qa, qv = pick(text["text_audio"]), pick(text["text_video"])
    elif cfg["queries"] == "cls":
        qa = qv = pick(text["text_cls"])
    else:
        raise ValueError(f"unknown queries {cfg['queries']!r}")
    return torch.from_numpy(np.ascontiguousarray(qa)), torch.from_numpy(np.ascontiguousarray(qv))


@torch.no_grad()
def predict(model, split: dict, device, batch_size=256, amp=False) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    pa, pv = [], []
    audio, video = split["audio"], split["video"]
    for i in range(0, len(audio), batch_size):
        sl = slice(i, i + batch_size)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(audio[sl].to(device).float(), video[sl].to(device).float(),
                        pad_mask(split["audio_len"][sl], audio.shape[1], device),
                        pad_mask(split["video_len"][sl], video.shape[1], device))
        pa.append(torch.sigmoid(out["audible"].float()).cpu().numpy())
        pv.append(torch.sigmoid(out["visible"].float()).cpu().numpy())
    return np.concatenate(pa), np.concatenate(pv)


def train(cfg: dict, data_cfg: dict, name: str, limit: int = 0, log=print) -> dict:
    t_start = time.time()
    tc = cfg["train"]
    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])
    device = pick_device()
    amp = device.type == "cuda"

    store = EmbeddingStore(cfg["embeddings"])
    key = AnswerKey(data_cfg)
    splits = {s: [c for c in split_ids(data_cfg, s) if c in store] for s in ("train", "val")}
    if limit:
        splits = {s: c[:limit] for s, c in splits.items()}
    log(f"device {device}; train {len(splits['train'])} / val {len(splits['val'])} clips from {cfg['embeddings']}")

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

    qa, qv = text_queries(store, cfg)
    mc = cfg["model"]
    model = Stage1Model(
        qa, qv, d_audio=data["train"]["audio"].shape[-1], d_video=data["train"]["video"].shape[-1],
        kind=mc["kind"], d_model=mc["d_model"], layers=mc["layers"], heads=mc["heads"], dropout=mc["dropout"],
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"model: {mc['kind']}, {n_params / 1e6:.2f}M trainable parameters")

    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    n_train = len(splits["train"])
    steps_per_epoch = math.ceil(n_train / tc["batch_size"])
    total, warmup = tc["epochs"] * steps_per_epoch, tc["warmup_epochs"] * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    out_dir, res_dir = Path("outputs/stage1") / name, Path("results/stage1") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    try:
        from torch.utils.tensorboard import SummaryWriter

        tb = SummaryWriter(out_dir / "tensorboard")
    except ImportError:
        tb = None

    history, best, best_probs = [], None, None
    sel = cfg["select_metric"]
    gen = torch.Generator().manual_seed(tc["seed"])
    step = 0
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        t0, losses = time.time(), []
        for idx in torch.randperm(n_train, generator=gen).split(tc["batch_size"]):
            a = data["train"]["audio"][idx].to(device, non_blocking=True).float()
            v = data["train"]["video"][idx].to(device, non_blocking=True).float()
            y = data["train"]["targets"][idx].to(device)
            a_pad = pad_mask(data["train"]["audio_len"][idx], a.shape[1], device)
            v_pad = pad_mask(data["train"]["video_len"][idx], v.shape[1], device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(a, v, a_pad, v_pad)
            loss = stage1_loss({k: t.float() for k, t in logits.items()},
                               {"audible": y[..., 0], "visible": y[..., 1]})
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            sched.step()
            step += 1
            losses.append(loss.item())

        prob_a, prob_v = predict(model, data["val"], device, amp=amp)
        m = stage1_metrics(prob_a, prob_v, val_targets, val_slices)
        m.update(epoch=epoch, train_loss=float(np.mean(losses)), lr=sched.get_last_lr()[0],
                 epoch_seconds=time.time() - t0)
        history.append(m)
        with open(res_dir / "metrics.jsonl", "a" if epoch > 1 else "w") as f:
            f.write(json.dumps(m) + "\n")
        if tb:
            for k, v in m.items():
                if isinstance(v, float) and not math.isnan(v):
                    tb.add_scalar(k.replace("[", "/").replace("]", ""), v, epoch)
        improved = best is None or m[sel] > best[sel]
        if improved:
            best, best_probs = m, (prob_a, prob_v)
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "metrics": m}, out_dir / "best.pt")
        torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "metrics": m}, out_dir / "last.pt")
        log(f"epoch {epoch:3d} loss {m['train_loss']:.4f} | val mAP A {m['map_a']:.3f} V {m['map_v']:.3f} | "
            f"off-screen AP {m['offscreen_ap']:.3f} (given audible {m['offscreen_ap_given_audible']:.3f})"
            f"{' *' if improved else ''} [{m['epoch_seconds']:.0f}s]")
    if tb:
        tb.close()

    per_class_table(key.classes, *best_probs, val_targets).to_csv(res_dir / "per_class.csv", index=False)
    write_summary(res_dir, name, cfg, best, history, n_params, time.time() - t_start, len(splits["train"]),
                  len(splits["val"]))
    return best


def write_summary(res_dir, name, cfg, best, history, n_params, seconds, n_train, n_val) -> None:
    rows = {f"{name} (epoch {best['epoch']})": best}
    v0 = Path("results/stage1/v0") / Path(cfg["embeddings"]).name / "metrics.json"
    if v0.exists():
        v0m = json.loads(v0.read_text())
        b = max(v0m, key=lambda k: v0m[k]["offscreen_ap"])
        rows[f"v0 zero-shot ({b})"] = v0m[b]
    curve = ["| epoch | train loss | mAP A | mAP V | off-screen AP | given audible |", "|---|---|---|---|---|---|"]
    curve += [f"| {m['epoch']} | {m['train_loss']:.4f} | {m['map_a']:.3f} | {m['map_v']:.3f} | "
              f"{m['offscreen_ap']:.3f} | {m['offscreen_ap_given_audible']:.3f} |" for m in history]
    lines = [
        f"# Stage 1 {cfg['version']}: {name}",
        "",
        f"Train {n_train:,} / val {n_val:,} clips; {n_params / 1e6:.2f}M trainable parameters; "
        f"{seconds / 60:.1f} min. Best epoch by val `{cfg['select_metric']}`. Thresholds for best F1 are tuned on "
        "val, so treat them as optimistic.",
        "",
        "## Best epoch (val)",
        "",
        *metrics_table(rows, MAIN_KEYS),
        "",
        *metrics_table(rows, SLICE_KEYS),
        "",
        f"Best-F1 thresholds: A ≥ {best['best_f1_audible_threshold']:.2f}, V < {best['best_f1_visible_threshold']:.2f}. "
        "Per-class AP: `per_class.csv`. Every epoch: `metrics.jsonl`.",
        "",
        "## Learning curve",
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
