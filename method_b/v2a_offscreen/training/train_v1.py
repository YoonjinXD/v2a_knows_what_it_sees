"""v1 training on cached PE-AV embeddings: only the decoders learn (Section 5).

Train on the train split, pick the best epoch on val, never touch test. Every epoch is scored on val with the
plain metrics of eval/metrics.py (one global threshold on the off-screen score O, tuned on val). Writes
  outputs/stage1/<name>/   best.pt, last.pt, config.yaml, tensorboard/                       (git-ignored)
  evaluation/results/<name>/   summary.md, run.json, metrics.jsonl (one line per epoch, epoch 0 = untrained),
                           tracked.npz (logits of a few val clips after every epoch), and for the best epoch
                           val_logits.npz, eval.json, per_class.csv (eval/report.py: write_eval)  (small, pushed)
method_b/notebooks/pe-av/02_v1_av_decoders.ipynb reads all of it.

Round-4 options (configs/model/v1_av.yaml; all off by default, so older configs train exactly as before):
  audio_extra: ast       A also reads the AST tokens of method_b/scripts/features/extract_ast.py (pipeline step 8), from
                         ast_embeddings
  offscreen_head: true   a third decoder learns a correction to the product rule, O = σ(z_off) (models/v1.py)
  loss.kind: asl         asymmetric loss for the rare positives instead of BCE (training/losses.py)
  augment.*              token masking and mixup on the training batches (training/augment.py)

Cross-fitting for v3 (crossfit.folds = 4, crossfit.index = i; off by default): train on 3 of 4 train folds (whole
YouTube videos per fold, data/splits.py: crossfit_folds) and, at the end, answer the held-out fold with the best
epoch: outputs/stage1/<name>/heldout_logits.npz (clip ids + z_a, z_v, z_off, float32). v3 trains on these answers
(training/answers.py, docs/v3_design.md); run.json's heldout_eval has their BCE next to train_eval's.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from v2a_offscreen.data.embeddings import EmbeddingStore
from v2a_offscreen.data.splits import crossfit_folds
from v2a_offscreen.eval.metrics import bce, evaluate, sigmoid
from v2a_offscreen.eval.report import (
    ACC_KEYS,
    MAIN_KEYS,
    SLICE_KEYS,
    SLICE_NAMES,
    AnswerKey,
    metrics_table,
    split_ids,
    thresholds_line,
    write_eval,
)
from v2a_offscreen.models.v1 import Stage1Model
from v2a_offscreen.training.augment import AUGMENT_KEYS, augment_batch
from v2a_offscreen.training.common import git_commit, load_lengths, load_tokens, pad_mask, pick_device, to_plain
from v2a_offscreen.training.losses import LOSS_KINDS, stage1_loss

DEFAULT_TRACK = ["oRLzsvwP-0I_000030"]  # the notebooks' default val clip (wildfire + narrator)
AUDIO_EXTRA = {"ast": "ast_tokens"}       # second audio encoder -> its token array in the store


def options(cfg: dict) -> dict:
    """The round-4 options with their defaults (configs written before round 4 have none of them)."""
    return {"audio_extra": cfg.get("audio_extra"), "offscreen_head": bool(cfg.get("offscreen_head", False)),
            "loss": cfg.get("loss") or {"kind": "bce"}, "augment": cfg.get("augment") or {},
            "crossfit": {"folds": 0, "index": 0, "seed": 0, **(cfg.get("crossfit") or {})}}


def check_config(cfg: dict) -> list[str]:
    """Problems that would stop a v1 run, found before it is queued (method_b/scripts/train_v1.py --check)."""
    o, problems = options(cfg), []
    if not Path(cfg["embeddings"], "meta.yaml").exists():
        problems.append(f"no embeddings at {cfg['embeddings']} (pipeline step 4)")
    text = cfg.get("text_queries") or Path(cfg["embeddings"], "text.npz")
    if not Path(text).exists():
        problems.append(f"no class-query text embeddings at {text} (set text_queries to PE-AV's text.npz)")
    if o["audio_extra"] is not None:
        if o["audio_extra"] not in AUDIO_EXTRA:
            problems.append(f"audio_extra must be null or one of {sorted(AUDIO_EXTRA)}, not {o['audio_extra']!r}")
        elif not Path(cfg.get("ast_embeddings", ""), "meta.yaml").exists():
            problems.append(f"no AST embeddings at {cfg.get('ast_embeddings')} (pipeline step 8)")
    if (o["audio_extra"] or o["offscreen_head"]) and cfg["model"]["kind"] != "decoder":
        problems.append("audio_extra and offscreen_head need model.kind: decoder")
    if o["loss"].get("kind", "bce") not in LOSS_KINDS:
        problems.append(f"loss.kind must be one of {LOSS_KINDS}")
    if set(o["augment"]) - set(AUGMENT_KEYS):
        problems.append(f"unknown augment keys {sorted(set(o['augment']) - set(AUGMENT_KEYS))}")
    folds, index = o["crossfit"]["folds"], o["crossfit"]["index"]
    if folds and not (isinstance(folds, int) and folds >= 2 and isinstance(index, int) and 0 <= index < folds):
        problems.append(f"crossfit needs folds >= 2 and 0 <= index < folds (or folds: 0), got {o['crossfit']}")
    return problems


def load_extra(store: EmbeddingStore, clips: list[str], key: str) -> tuple[torch.Tensor, torch.Tensor]:
    """A second audio encoder's tokens (N, T, H) float16 and real token counts (N,) (its lengths array, (N, 1))."""
    tokens = load_tokens(store, clips, key, 1)
    lengths = np.asarray(store.get("lengths", clips), dtype=np.int64).reshape(len(clips), -1)[:, 0]
    return tokens, torch.from_numpy(np.clip(lengths, 1, tokens.shape[1]))


def text_queries(store: EmbeddingStore, cfg: dict, classes: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """The 309 class queries from PE-AV's text.npz: the store's own, or `text_queries` for caches without one
    (DAC-VAE + PE-Core)."""
    text = store.text(cfg.get("text_queries"))
    if text["classes"].astype(str).tolist() != classes:
        raise ValueError("the class order of the text queries does not match the answer key")
    pick = (lambda a: a.mean(0)) if cfg["template"] == "mean" else (lambda a: a[int(cfg["template"])])
    if cfg["queries"] == "head":
        qa, qv = pick(text["text_audio"]), pick(text["text_video"])
    elif cfg["queries"] == "cls":
        qa = qv = pick(text["text_cls"])
    else:
        raise ValueError(f"unknown queries {cfg['queries']!r}")
    return torch.from_numpy(np.ascontiguousarray(qa)), torch.from_numpy(np.ascontiguousarray(qv))


def model_inputs(split: dict, idx, device) -> dict:
    """The model's keyword inputs for some clips of a loaded split: tokens and padding masks (and the second audio
    encoder's, when the split has them)."""
    a = split["audio"][idx].to(device, non_blocking=True).float()
    v = split["video"][idx].to(device, non_blocking=True).float()
    kw = {"audio_tokens": a, "video_tokens": v, "audio_pad": pad_mask(split["audio_len"][idx], a.shape[1], device),
          "video_pad": pad_mask(split["video_len"][idx], v.shape[1], device)}
    if "extra" in split:
        x = split["extra"][idx].to(device, non_blocking=True).float()
        kw.update(extra_tokens=x, extra_pad=pad_mask(split["extra_len"][idx], x.shape[1], device))
    return kw


HEAD_KEYS = {"audible": "a", "visible": "v", "offscreen": "off"}


@torch.no_grad()
def predict_logits(model, split: dict, device, batch_size=256, amp=False) -> dict[str, np.ndarray]:
    """Raw logits for every clip of a loaded split, each (N, C) float32: "a" and "v", and "off" when the model has
    the learned off-screen head."""
    model.eval()
    out: dict[str, list] = {}
    for i in range(0, len(split["audio"]), batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(**model_inputs(split, slice(i, i + batch_size), device))
        for head, z in logits.items():
            out.setdefault(HEAD_KEYS[head], []).append(z.float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def predict(model, split: dict, device, batch_size=256, amp=False) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities sigmoid(z) of A and V for every clip of a loaded split."""
    z = predict_logits(model, split, device, batch_size, amp)
    return sigmoid(z["a"]), sigmoid(z["v"])


def tracked_clips(key: AnswerKey, val_clips: list[str], wanted: list[str], extra: int, seed: int = 0) -> list[str]:
    """Val clips whose logits are saved after every epoch: `wanted` (if in val) plus `extra` others that have both
    an off-screen (A) and an on-screen (AV) sound, picked at random but reproducibly."""
    chosen = [c for c in wanted if c in val_clips]
    pool = [c for c in val_clips if c not in chosen and {"A", "AV"} <= set(key._by_clip[c]["modality"])]
    rng = np.random.default_rng(seed)
    chosen += [str(c) for c in rng.choice(pool, size=min(extra, len(pool)), replace=False)] if pool else []
    return chosen


def train(cfg: dict, data_cfg: dict, name: str, limit: int = 0, log=print) -> dict:
    t_start = time.time()
    tc = cfg["train"]
    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])
    device = pick_device()
    amp = device.type == "cuda"

    opt_cfg = options(cfg)
    store = EmbeddingStore(cfg["embeddings"])
    extra_store = EmbeddingStore(cfg["ast_embeddings"]) if opt_cfg["audio_extra"] else None
    key = AnswerKey(data_cfg)
    splits = {s: [c for c in split_ids(data_cfg, s) if c in store and (extra_store is None or c in extra_store)]
              for s in ("train", "val")}
    if extra_store is not None:
        missing = {s: sum(c in store and c not in extra_store for c in split_ids(data_cfg, s)) for s in splits}
        if any(missing.values()):
            log(f"WARNING: clips without {opt_cfg['audio_extra']} tokens are left out: {missing}")
    if limit:
        splits = {s: c[:limit] for s, c in splits.items()}
    cf = opt_cfg["crossfit"]
    if cf["folds"]:  # v3 inputs: train on all folds but one, answer that one at the end
        fold_of = crossfit_folds({c: set(key._by_clip[c]["label"]) for c in splits["train"]}, cf["folds"], cf["seed"])
        splits["heldout"] = [c for c in splits["train"] if fold_of[c] == cf["index"]]
        splits["train"] = [c for c in splits["train"] if fold_of[c] != cf["index"]]
        log(f"cross-fit: fold {cf['index']} of {cf['folds']} held out ({len(splits['heldout'])} train clips)")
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
        if extra_store is not None:
            data[s]["extra"], data[s]["extra_len"] = load_extra(extra_store, clips, AUDIO_EXTRA[opt_cfg["audio_extra"]])
    val_targets = data["val"]["targets"].numpy()
    val_slices = key.slices(splits["val"])
    log(f"loaded tokens in {time.time() - t_start:.0f}s: audio {tuple(data['train']['audio'].shape)}, "
        f"video {tuple(data['train']['video'].shape)}"
        + (f", {opt_cfg['audio_extra']} {tuple(data['train']['extra'].shape)}" if extra_store is not None else ""))

    qa, qv = text_queries(store, cfg, key.classes)
    mc = cfg["model"]
    model = Stage1Model(
        qa, qv, d_audio=data["train"]["audio"].shape[-1], d_video=data["train"]["video"].shape[-1],
        kind=mc["kind"], d_model=mc["d_model"], layers=mc["layers"], heads=mc["heads"], dropout=mc["dropout"],
        d_audio_extra=data["train"]["extra"].shape[-1] if extra_store is not None else None,
        offscreen_head=opt_cfg["offscreen_head"],
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"model: {mc['kind']}, {n_params / 1e6:.2f}M trainable parameters"
        + (", learned off-screen head" if opt_cfg["offscreen_head"] else "")
        + f"; loss {opt_cfg['loss'].get('kind', 'bce')}; augment {opt_cfg['augment'] or 'none'}")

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
    out_dir, res_dir = Path("outputs/stage1") / name, Path("evaluation/results") / name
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
    tracked = {"epoch": [], "z_a": [], "z_v": [], "z_off": []}
    val_off = val_targets[..., 0] * (1 - val_targets[..., 1])

    def evaluate_val(epoch: int) -> dict:
        z = predict_logits(model, data["val"], device, amp=amp)
        m = evaluate(z["a"], z["v"], val_targets, val_slices, z_off=z.get("off"))  # thresholds tuned on val
        m.update(epoch=epoch, val_loss_a=bce(z["a"], val_targets[..., 0]), val_loss_v=bce(z["v"], val_targets[..., 1]))
        m["val_loss"] = m["val_loss_a"] + m["val_loss_v"]
        if "off" in z:  # val BCE (whatever the training loss), so runs stay comparable
            m["val_loss_off"] = bce(z["off"], val_off)
            m["val_loss"] += m["val_loss_off"]
        tracked["epoch"].append(epoch)
        for k in ("a", "v", "off"):
            if k in z:
                tracked[f"z_{k}"].append(z[k][track_idx])
        return m

    def save(path: Path, epoch: int, m: dict) -> None:
        torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "metrics": to_plain(m)}, path)

    m0 = evaluate_val(0)  # the untrained decoders: where the curves start
    m0.update(train_loss=None, train_loss_a=None, train_loss_v=None, lr=0.0, epoch_seconds=0.0, steps=[], losses=[])
    history, best = [m0], None
    with open(res_dir / "metrics.jsonl", "w") as f:
        f.write(json.dumps(to_plain(m0)) + "\n")
    sel = cfg["select_metric"]
    gen = torch.Generator().manual_seed(tc["seed"])
    step = 0
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        t0, losses, parts, curve, window = time.time(), [], {}, [], []
        for idx in torch.randperm(n_train, generator=gen).split(tc["batch_size"]):
            kw = model_inputs(data["train"], idx, device)
            y = data["train"]["targets"][idx].to(device).float()
            targets = {"audible": y[..., 0], "visible": y[..., 1]}
            if opt_cfg["offscreen_head"]:
                targets["offscreen"] = y[..., 0] * (1 - y[..., 1])
            kw, targets = augment_batch(kw, targets, opt_cfg["augment"])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(**kw)
            loss, head = stage1_loss({k: t.float() for k, t in logits.items()}, targets, return_parts=True,
                                     cfg=opt_cfg["loss"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            sched.step()
            step += 1
            losses.append(loss.item())
            window.append(loss.item())
            for k, v_ in head.items():
                parts.setdefault(k, []).append(v_)
            if len(window) == log_every:
                curve.append((step, float(np.mean(window))))
                window = []
        if window:
            curve.append((step, float(np.mean(window))))

        m = evaluate_val(epoch)
        m.update(train_loss=float(np.mean(losses)), train_loss_a=float(np.mean(parts["audible"])),
                 train_loss_v=float(np.mean(parts["visible"])), lr=sched.get_last_lr()[0],
                 epoch_seconds=time.time() - t0, steps=[s for s, _ in curve], losses=[x for _, x in curve])
        if "offscreen" in parts:
            m["train_loss_off"] = float(np.mean(parts["offscreen"]))
        history.append(m)
        with open(res_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(to_plain(m)) + "\n")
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
            f"V {m['map_v']:.3f} off {m['map_off']:.3f} | off-screen F1 {m['f1_off']:.3f}"
            f"{' *' if improved else ''} [{m['epoch_seconds']:.0f}s]")
    if tb:
        tb.close()
    minutes_training = (time.time() - t_start) / 60

    # The best epoch: its val logits, metrics and per-class table, and how well it fits its own training clips.
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=True)["model"])
    z_train = predict_logits(model, data["train"], device, amp=amp)
    y_train = data["train"]["targets"].numpy()
    train_eval = {"A": {"bce": bce(z_train["a"], y_train[..., 0])}, "V": {"bce": bce(z_train["v"], y_train[..., 1])}}
    if "off" in z_train:
        train_eval["off"] = {"bce": bce(z_train["off"], y_train[..., 0] * (1 - y_train[..., 1]))}
    heldout_eval = None
    if "heldout" in data:  # cross-fit: answer the fold this run never trained on (v3's training inputs)
        z_held = predict_logits(model, data["heldout"], device, amp=amp)
        y_held = data["heldout"]["targets"].numpy()
        heldout_eval = {"A": {"bce": bce(z_held["a"], y_held[..., 0])}, "V": {"bce": bce(z_held["v"], y_held[..., 1])}}
        if "off" in z_held:
            heldout_eval["off"] = {"bce": bce(z_held["off"], y_held[..., 0] * (1 - y_held[..., 1]))}
        np.savez_compressed(out_dir / "heldout_logits.npz", clips=np.array(splits["heldout"]),
                            **{f"z_{k}": z.astype(np.float32) for k, z in z_held.items()})
        log(f"held-out fold answered: {len(splits['heldout'])} clips -> {out_dir / 'heldout_logits.npz'}")
    z_val = predict_logits(model, data["val"], device, amp=amp)
    ev = write_eval(res_dir, z_val["a"], z_val["v"], splits["val"], key, extra={"epoch": best["epoch"]},
                    z_off=z_val.get("off"))
    np.savez_compressed(res_dir / "tracked.npz", clips=np.array(track_ids), epochs=np.array(tracked["epoch"]),
                        best_epoch=np.array(best["epoch"]),
                        **{k: np.stack(v).astype(np.float16) for k, v in tracked.items() if k != "epoch" and v})

    seconds = time.time() - t_start
    run = {
        "name": name, "version": cfg["version"], "config": cfg, "trainable_params": n_params,
        "params_by_module": {n: sum(p.numel() for p in mod.parameters())
                             for n, mod in model.named_children()},
        "clips": {s: len(c) for s, c in splits.items()},
        "steps_per_epoch": steps_per_epoch, "best_epoch": best["epoch"], "select_metric": sel,
        "device": str(device) if device.type != "cuda" else torch.cuda.get_device_name(0),
        "minutes_training": round(minutes_training, 2), "minutes_total": round(seconds / 60, 2),
        "tracked_clips": track_ids, "git": git_commit(),
        "tokens": {"audio": list(data["train"]["audio"].shape[1:]), "video": list(data["train"]["video"].shape[1:]),
                   "queries": list(qa.shape),
                   **({"extra": list(data["train"]["extra"].shape[1:])} if extra_store is not None else {})},
        "train_eval": train_eval,
    }
    if heldout_eval is not None:
        run.update(crossfit=cf, heldout_eval=heldout_eval)
    (res_dir / "run.json").write_text(json.dumps(to_plain(run), indent=1))
    write_summary(res_dir, run, history, ev)
    return best


def write_summary(res_dir: Path, run: dict, history: list[dict], ev: dict) -> None:
    """evaluation/results/<name>/summary.md from run.json, metrics.jsonl and eval.json (evaluation/evaluate.py
    rewrites it for older runs the same way)."""
    cfg, name, clips = run["config"], run["name"], run["clips"]
    rows = {f"{name} (epoch {run['best_epoch']})": ev}
    v0 = Path("evaluation/results/v0") / Path(cfg["embeddings"]).name / "eval.json"
    if v0.exists():
        rows["v0 zero-shot"] = json.loads(v0.read_text())

    def f4(x):
        return "–" if x is None else f"{x:.4f}"

    # runs from before 2026-12-02 logged the old metrics per epoch (off-screen AP over all pairs, not mAP off)
    off_key, off_name = ("map_off", "mAP off") if "map_off" in history[-1] else ("offscreen_ap", "off-screen AP (old)")
    curve = [f"| epoch | train loss | val loss | mAP A | mAP V | {off_name} |", "|---|---|---|---|---|---|"]
    curve += [f"| {m['epoch']} | {f4(m['train_loss'])} | {f4(m['val_loss'])} | {m['map_a']:.3f} | {m['map_v']:.3f} | "
              f"{m[off_key]:.3f} |" for m in history]
    held = (f" ({clips['calib']:,} more train clips were held out for the old calibrations and not trained on)"
            if "calib" in clips else
            f" (cross-fit for v3: {clips['heldout']:,} more train clips, fold {cfg['crossfit']['index']} of "
            f"{cfg['crossfit']['folds']}, were held out and answered at the end)" if "heldout" in clips else "")
    lines = [
        f"# Stage 1 {cfg['version']}: {name}",
        "",
        (f"Train {clips['train']:,} / val {clips['val']:,} clips{held}; {run['trainable_params'] / 1e6:.2f}M trainable "
         f"parameters; {run['minutes_total']:.1f} min. Best epoch by val `{run['select_metric']}`."),
        "",
        "## Best epoch (val)",
        "",
        *metrics_table(rows, MAIN_KEYS),
        "",
        *metrics_table(rows, ACC_KEYS),
        "",
        thresholds_line(ev) + " Tuned on val, so the thresholded numbers are a little optimistic.",
        "",
        "Off-screen F1 by clip slice:",
        "",
        *metrics_table(rows, SLICE_KEYS, SLICE_NAMES),
        "",
        "Per class: `per_class.csv`. Every epoch: `metrics.jsonl`. Val logits: `val_logits.npz`. Figures: "
        "`method_b/notebooks/pe-av/02_v1_av_decoders.ipynb`.",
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
