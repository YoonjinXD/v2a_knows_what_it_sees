"""v2 training (phase 4): the Sync decoder on sync examples, on top of a frozen v1 run (docs/v2_sync_design.md).

Only S learns. A and V are the base v1 run's, read from its saved val logits, so v2's A and V columns are v1's
exactly. Training examples are 6 s windows from train clips: matching (S = 1), shifted or swapped (S = 0), drawn
afresh every epoch (data/sync.py). The input to the decoder is PE-AV's frozen fused tokens, re-run on the cached
audio and video tokens (encoders/pe_av.py: AVFusion), or, for the control, the raw tokens through a small trained
fusion (models/v2.py).

Every epoch is scored on val twice: on a fixed val sync set (ROC AUC of matching against shifted, swapped and
same-video swapped; the selection metric is the mean of the first two), and on the real task, z_s for every whole
val clip combined with the base run's z_a, z_v (O = σ(z_a)(1 − σ(z_v)σ(z_s)), one threshold t_O tuned on val).
Test is never touched. Writes
  outputs/stage1/<name>/   best.pt, last.pt, config.yaml                                            (git-ignored)
  evaluation/results/<name>/   summary.md, run.json, metrics.jsonl (one line per epoch, epoch 0 = untrained),
                           sync_val.npz (S on the val sync set at the best epoch), and for the best epoch
                           val_logits.npz (the base run's z_a, z_v and v2's z_s), eval.json, per_class.csv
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
from v2a_offscreen.data.sync import (
    MATCHING,
    SyncPool,
    SyncSampler,
    audio_stationarity,
    mean_audio_token,
)
from v2a_offscreen.encoders.pe_av import AVFusion, align_video_to_audio
from v2a_offscreen.eval.metrics import evaluate, stage1_metrics, sync_effect, sync_scores
from v2a_offscreen.eval.report import (
    ACC_KEYS,
    MAIN_KEYS,
    SLICE_KEYS,
    SLICE_NAMES,
    AnswerKey,
    load_logits,
    metrics_table,
    split_ids,
    write_eval,
)
from v2a_offscreen.models.v2 import build_sync_model
from v2a_offscreen.training.common import git_commit, load_tokens, pad_mask, pick_device, to_plain
from v2a_offscreen.training.losses import stage1_loss

REAL_KEYS = ["map_off", "f1_off", "precision_off", "recall_off", "t_o"]
SYNC_KINDS = ["shifted", "swapped", "swapped_same_video"]


def check_config(cfg: dict) -> list[str]:
    """Problems that would make a run fail late (after hours of training). Empty = fine."""
    problems = []
    base = Path("evaluation/results") / str(cfg.get("base_run")) / "val_logits.npz"
    if not base.exists():
        problems.append(f"base run: {base} not found (train the v1 run first: method_b/pipeline/06_train_v1.sh)")
    if cfg.get("input") not in ("pe_fusion", "learned"):
        problems.append(f"input must be pe_fusion or learned, not {cfg.get('input')!r}")
    if cfg.get("input") == "pe_fusion" and not (Path(cfg["model_dir"]) / "config.json").exists():
        problems.append(f"model_dir: no PE-AV weights in {cfg['model_dir']} (method_b/pipeline/03_download_models.sh)")
    if not (Path(cfg["embeddings"]) / "meta.yaml").exists():
        problems.append(f"embeddings: nothing extracted in {cfg['embeddings']} (method_b/pipeline/04_extract_pe_av.sh)")
    return problems


def _queries(store: EmbeddingStore, cfg: dict) -> torch.Tensor:
    t = store.text()["text_av"]
    q = t.mean(0) if cfg["template"] == "mean" else t[int(cfg["template"])]
    return torch.from_numpy(np.ascontiguousarray(q))


def train_sync(cfg: dict, data_cfg: dict, name: str, limit: int = 0, log=print) -> dict:
    t_start = time.time()
    tc, sc = cfg["train"], cfg["sync"]
    torch.manual_seed(tc["seed"])
    rng = np.random.default_rng(tc["seed"])
    device = pick_device()
    amp = device.type == "cuda"

    store = EmbeddingStore(cfg["embeddings"])
    key = AnswerKey(data_cfg)
    splits = {s: [c for c in split_ids(data_cfg, s) if c in store] for s in ("train", "val")}
    if limit:
        splits = {s: c[:limit] for s, c in splits.items()}

    # A and V: the base v1 run's val logits, frozen
    base_dir = Path("evaluation/results") / cfg["base_run"]
    b_clips, b_za, b_zv = load_logits(base_dir / "val_logits.npz")
    row = {c: i for i, c in enumerate(b_clips)}
    missing = [c for c in splits["val"] if c not in row]
    if missing:
        raise SystemExit(f"base run {cfg['base_run']} has no val logits for {len(missing)} val clips, "
                         f"e.g. {missing[0]}")
    z_a = b_za[[row[c] for c in splits["val"]]]
    z_v = b_zv[[row[c] for c in splits["val"]]]
    log(f"device {device}; train {len(splits['train'])} / val {len(splits['val'])} clips; A and V from "
        f"{base_dir} (frozen); input {cfg['input']}")

    data = {}
    for s, clips in splits.items():
        data[s] = {
            "audio": load_tokens(store, clips, "audio_tokens", 1),
            "video": load_tokens(store, clips, "video_tokens", 1),
            "targets": key.targets(clips),
            "lengths": np.asarray(store.get("lengths", clips), dtype=np.int64).reshape(-1, 2),
        }
    val_targets, val_slices = data["val"]["targets"], key.slices(splits["val"])
    log(f"loaded tokens in {time.time() - t_start:.0f}s: audio {tuple(data['train']['audio'].shape)}, "
        f"video {tuple(data['train']['video'].shape)}")

    # Where shifts cannot be seen, no shifted examples: static images (VGGSounder flag) and the most stationary
    # audio. The cut is a train quantile, fixed by the config before training.
    mean_tok = mean_audio_token(data["train"]["audio"])
    stationarity = {s: audio_stationarity(data[s]["audio"], mean_tok) for s in data}
    cut = float(np.quantile(stationarity["train"], sc["stationary_quantile"]))
    samplers, shift_rule = {}, {"stationarity_cut": cut, "stationary_quantile": sc["stationary_quantile"]}
    for s, clips in splits.items():
        static = key.slices(clips)["static_image"]
        can_shift = ~static & (stationarity[s] < cut)
        lengths = data[s]["lengths"]
        pool = SyncPool(clips, data[s]["targets"], lengths[:, 0], lengths[:, 1], can_shift)
        samplers[s] = SyncSampler(pool, sc["window_seconds"], tuple(sc["shift_seconds"]), sc["mix"],
                                  sc["same_video_swap"])
        shift_rule[s] = {"clips_with_av": len(samplers[s].video_clips), "static_image": int(static.sum()),
                         "stationary": int((stationarity[s] >= cut).sum()),
                         "can_shift": int(can_shift[samplers[s].video_clips].sum()),
                         "with_same_video_partner": len(samplers[s].mates)}
    val_set = samplers["val"].fixed_set(seed=sc["val_seed"])
    log(f"sync examples: {len(samplers['train'].video_clips)} train clips with an AV class per epoch; val sync "
        f"set {len(val_set)} examples; shifts allowed for {shift_rule['train']['can_shift']} train clips "
        f"(stationarity cut {cut:.3f})")

    fusion = None
    if cfg["input"] == "pe_fusion":
        t0 = time.time()
        fusion = AVFusion.from_pretrained(cfg["model_dir"]).to(device)
        log(f"frozen PE-AV fusion loaded in {time.time() - t0:.0f}s "
            f"({sum(p.numel() for p in fusion.parameters()) / 1e6:.0f}M parameters)")
    h_audio, h_video = data["train"]["audio"].shape[-1], data["train"]["video"].shape[-1]
    model = build_sync_model(cfg, _queries(store, cfg), fusion.d_model if fusion else None, h_audio, h_video).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"Sync model: {n_params / 1e6:.2f}M trainable parameters")

    def inputs(a, v, a_len=None, v_len=None) -> dict:
        """Model inputs for windows (no lengths) or whole clips (real lengths, padded clips masked)."""
        a, v = a.to(device, non_blocking=True).float(), v.to(device, non_blocking=True).float()
        if a_len is not None:
            a_len, v_len = a_len.to(device), v_len.to(device)
        pad = pad_mask(a_len, a.shape[1], device) if a_len is not None else None
        if fusion is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                fused, _ = fusion(a, v, a_len, v_len)
            return {"fused": fused.float(), "pad": pad}
        return {"audio": a, "video": align_video_to_audio(v, a.shape[1], a_len, v_len), "pad": pad}

    def forward(kw: dict) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            return model(**kw).float()

    @torch.no_grad()
    def sync_logits(examples, sampler, split, bs=128) -> tuple[np.ndarray, np.ndarray]:
        """S logits (n, C) and loss masks (n, C) for a list of sync examples."""
        model.eval()
        z, masks = [], []
        for i in range(0, len(examples), bs):
            ex = examples[i : i + bs]
            a, v = sampler.gather(ex, data[split]["audio"], data[split]["video"])
            z.append(forward(inputs(a, v)).cpu().numpy())
            masks.append(sampler.labels(ex)[1])
        return np.concatenate(z), np.concatenate(masks)

    @torch.no_grad()
    def clip_logits(split: str, bs: int = 64) -> np.ndarray:
        """z_s for every whole clip of a split (N, C), padded clips masked."""
        model.eval()
        d, out = data[split], []
        lengths = torch.from_numpy(d["lengths"])
        for i in range(0, len(d["audio"]), bs):
            sl = slice(i, i + bs)
            out.append(forward(inputs(d["audio"][sl], d["video"][sl], lengths[sl, 0], lengths[sl, 1])).cpu().numpy())
        return np.concatenate(out)

    t_o_v1 = evaluate(z_a, z_v, val_targets)["t_o"]  # the base run's own threshold, for sync_effect
    val_kinds = np.array([e.kind for e in val_set])
    val_y = (val_kinds == MATCHING).astype(np.float32)

    def evaluate_val(epoch: int) -> tuple[dict, np.ndarray, np.ndarray]:
        z_sync, mask = sync_logits(val_set, samplers["val"], "val")
        kinds = np.repeat(val_kinds, mask.sum(1))
        m = sync_scores(z_sync[mask], kinds)
        y = np.repeat(val_y, mask.sum(1))
        zz = z_sync[mask]
        m["val_loss"] = float(np.mean(np.logaddexp(0.0, zz) - y * zz))
        z_s = clip_logits("val")
        ev = evaluate(z_a, z_v, val_targets, val_slices, z_s=z_s)
        m.update({k: ev[k] for k in REAL_KEYS})
        m.update(sync_effect(z_a, z_v, z_s, val_targets, t_o_v1, ev["t_o"]))
        m["epoch"] = epoch
        return m, z_sync, z_s

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=tc["lr"],
                            weight_decay=tc["weight_decay"])
    n_train = len(samplers["train"].video_clips)
    steps_per_epoch = math.ceil(n_train / tc["batch_size"])
    total, warmup = tc["epochs"] * steps_per_epoch, tc["warmup_epochs"] * steps_per_epoch
    log_every = max(1, steps_per_epoch // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    out_dir, res_dir = Path("outputs/stage1") / name, Path("evaluation/results") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    def save(path: Path, epoch: int, m: dict) -> None:
        torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "metrics": to_plain(m)}, path)

    m0, _, _ = evaluate_val(0)
    m0.update(train_loss=None, lr=0.0, epoch_seconds=0.0, steps=[], losses=[], kinds={})
    history, best = [m0], None
    with open(res_dir / "metrics.jsonl", "w") as f:
        f.write(json.dumps(to_plain(m0)) + "\n")
    sel = cfg["select_metric"]
    sampler, step = samplers["train"], 0
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        t0, losses, curve, window = time.time(), [], [], []
        examples = sampler.epoch(rng)
        kinds = {k: sum(e.kind == k for e in examples) for k in (MATCHING, *SYNC_KINDS)}
        for i in range(0, len(examples), tc["batch_size"]):
            ex = examples[i : i + tc["batch_size"]]
            a, v = sampler.gather(ex, data["train"]["audio"], data["train"]["video"])
            target, mask = sampler.labels(ex)
            logits = forward(inputs(a, v))
            loss = stage1_loss({"sync": logits}, {"sync": torch.from_numpy(target).to(device)},
                               {"sync": torch.from_numpy(mask).to(device)})
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            sched.step()
            step += 1
            losses.append(loss.item())
            window.append(loss.item())
            if len(window) == log_every:
                curve.append((step, float(np.mean(window))))
                window = []
        if window:
            curve.append((step, float(np.mean(window))))

        m, _, _ = evaluate_val(epoch)
        m.update(train_loss=float(np.mean(losses)), lr=sched.get_last_lr()[0], epoch_seconds=time.time() - t0,
                 steps=[s for s, _ in curve], losses=[x for _, x in curve], kinds=kinds)
        history.append(m)
        with open(res_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(to_plain(m)) + "\n")
        improved = best is None or m[sel] > best[sel]
        if improved:
            best = m
            save(out_dir / "best.pt", epoch, m)
        save(out_dir / "last.pt", epoch, m)
        log(f"epoch {epoch:3d} loss {m['train_loss']:.4f} (val {m['val_loss']:.4f}) | sync AUC shifted "
            f"{m['sync_auc[shifted]']:.3f} swapped {m['sync_auc[swapped]']:.3f} same-video "
            f"{m['sync_auc[swapped_same_video]']:.3f} | val mAP off {m['map_off']:.3f}, F1 off {m['f1_off']:.3f}"
            f"{' *' if improved else ''} [{m['epoch_seconds']:.0f}s]")
    minutes_training = (time.time() - t_start) / 60

    # The best epoch: S on the val sync set, and v2 on the real val task with the base run's A and V.
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=True)["model"])
    m_best, z_sync, z_s = evaluate_val(best["epoch"])
    keep = {k: v for k, v in m_best.items() if k.startswith(("sync_", "hiV_", "on_", "s_auc", "s_mean"))}
    ev = write_eval(res_dir, z_a, z_v, splits["val"], key, z_s=z_s,
                    extra={"epoch": best["epoch"], "base_run": cfg["base_run"], "t_o_v1": t_o_v1, **keep})
    mask = samplers["val"].labels(val_set)[1]
    np.savez_compressed(
        res_dir / "sync_val.npz", kinds=val_kinds,
        video_clip=np.array([splits["val"][e.video_clip] for e in val_set]),
        video_start=np.array([e.video_start for e in val_set]),
        audio_clip=np.array([splits["val"][e.audio_clip] for e in val_set]),
        audio_start=np.array([e.audio_start for e in val_set]),
        z_s=z_sync.astype(np.float16), mask=mask)

    seconds = time.time() - t_start
    run = {
        "name": name, "version": cfg["version"], "config": cfg, "base_run": cfg["base_run"],
        "trainable_params": n_params, "clips": {s: len(c) for s, c in splits.items()},
        "examples_per_epoch": n_train, "steps_per_epoch": steps_per_epoch, "val_sync_examples": len(val_set),
        "shift_rule": shift_rule, "best_epoch": best["epoch"], "select_metric": sel,
        "device": str(device) if device.type != "cuda" else torch.cuda.get_device_name(0),
        "minutes_training": round(minutes_training, 2), "minutes_total": round(seconds / 60, 2), "git": git_commit(),
    }
    (res_dir / "run.json").write_text(json.dumps(to_plain(run), indent=1))
    write_sync_summary(res_dir, run, history, ev, predict_nothing(val_targets, val_slices))
    return best


def write_sync_summary(res_dir: Path, run: dict, history: list[dict], ev: dict, nothing: dict | None = None) -> None:
    """evaluation/results/<name>/summary.md for a v2 run (evaluation/evaluate.py rewrites it the same way).
    `nothing`: the predict-nothing reference on the same val clips (accuracy means nothing without it)."""
    cfg, name = run["config"], run["name"]
    base = Path("evaluation/results") / run["base_run"] / "eval.json"
    rows = {f"{name} (epoch {run['best_epoch']})": ev}
    if base.exists():
        rows[f"{run['base_run']} (v1 base: A and V)"] = json.loads(base.read_text())
    if nothing is not None:
        rows["(predict nothing)"] = nothing

    def f3(x):
        return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"

    kinds = ["shifted", "swapped", "swapped_same_video"]
    sync_rows = ["| | " + " | ".join(f"matching vs {k.replace('_', ' ')}" for k in kinds) + " | vs all |",
                 "|---|" + "---|" * (len(kinds) + 1),
                 "| ROC AUC | " + " | ".join(f3(ev.get(f"sync_auc[{k}]")) for k in kinds) +
                 f" | {f3(ev.get('sync_auc_all'))} |",
                 "| pairs | " + " | ".join(str(ev.get(f"sync_pairs[{k}]", "–")) for k in kinds) +
                 f" | matching: {ev.get('sync_pairs[matching]', '–')} |"]
    curve = ["| epoch | train loss | val sync loss | AUC shifted | AUC swapped | AUC same video | mAP off | F1 off |",
             "|---|---|---|---|---|---|---|---|"]
    curve += [f"| {m['epoch']} | {f3(m.get('train_loss'))} | {f3(m.get('val_loss'))} | "
              f"{f3(m.get('sync_auc[shifted]'))} | {f3(m.get('sync_auc[swapped]'))} | "
              f"{f3(m.get('sync_auc[swapped_same_video]'))} | {f3(m.get('map_off'))} | {f3(m.get('f1_off'))} |"
              for m in history]
    rule = run.get("shift_rule", {})
    tr = rule.get("train", {})
    lines = [
        f"# Stage 1 {cfg['version']}: {name}",
        "",
        (f"Sync decoder (input: `{cfg['input']}`) on top of the frozen v1 run `{run['base_run']}` (its A and V). "
         f"{run['examples_per_epoch']:,} train clips with an AV class give one sync example each per epoch; "
         f"{run['trainable_params'] / 1e6:.2f}M trainable parameters; {run['minutes_total']:.1f} min. "
         f"Best epoch by val `{run['select_metric']}`."),
        "",
        "## Did S learn sync? (val sync set, best epoch)",
        "",
        *sync_rows,
        "",
        (f"`sync_auc` (the selection metric) = {f3(ev.get('sync_auc'))}, the mean of the first two. Swapped "
         "examples can be told apart by content alone (another scene); only the shifted and same-video columns "
         "show timing. 0.5 = chance."),
        "",
        "## Off-screen on VGGSounder val: v2 against its v1 base",
        "",
        *metrics_table(rows, MAIN_KEYS),
        "",
        *metrics_table(rows, ACC_KEYS),
        "",
        (f"Off-screen threshold (all classes; best off-screen F1 on val): O = σ(z_A)·(1 − σ(z_V)·σ(z_S)) ≥ "
         f"{ev['t_o']:.3g}; the v1 base alone, O = σ(z_A)·(1 − σ(z_V)) ≥ {ev.get('t_o_v1', float('nan')):.3g}. "
         "Tuned on val, so the thresholded numbers are a little optimistic."),
        "",
        "Off-screen F1 by clip slice:",
        "",
        *metrics_table(rows, SLICE_KEYS, SLICE_NAMES),
        "",
        "## What S changes on real val pairs",
        "",
        (f"- True off-screen pairs that v1's V calls visible (σ(z_V) ≥ 0.5), the case only S can fix: "
         f"{ev.get('hiV_off_pairs', '–')}; called off-screen by v1 {f3(ev.get('hiV_off_called_v1'))}, by v2 "
         f"{f3(ev.get('hiV_off_called_v2'))}."),
        (f"- True on-screen (AV) pairs wrongly called off-screen (the cost): v1 {f3(ev.get('on_called_v1'))}, v2 "
         f"{f3(ev.get('on_called_v2'))} of {ev.get('on_pairs', '–')}."),
        (f"- S alone: ROC AUC on-screen vs those off-screen pairs {f3(ev.get('s_auc_real[hiV]'))}, vs all "
         f"off-screen pairs {f3(ev.get('s_auc_real[off]'))}; mean P(in sync) on-screen {f3(ev.get('s_mean[on]'))}, "
         f"off-screen {f3(ev.get('s_mean[off]'))}."),
        "",
        "## Learning curve (epoch 0 = untrained)",
        "",
        *curve,
        "",
        "## Sync examples",
        "",
        (f"Window {cfg['sync']['window_seconds']} s, shifts {cfg['sync']['shift_seconds']} s, "
         f"mix {cfg['sync']['mix']}. "
         f"No shifted examples for static-image clips ({tr.get('static_image', '–')} train clips) or audio more "
         f"stationary than the train {rule.get('stationary_quantile', '–')} quantile "
         f"({f3(rule.get('stationarity_cut'))}; "
         f"{tr.get('stationary', '–')} train clips): {tr.get('can_shift', '–')} of {tr.get('clips_with_av', '–')} "
         f"train clips with an AV class can be shifted; {tr.get('with_same_video_partner', '–')} have a same-video "
         "partner. Val sync set: `sync_val.npz`."),
        "",
        "## Config",
        "",
        "```yaml",
        yaml.safe_dump(cfg, sort_keys=False).strip(),
        "```",
        "",
    ]
    (res_dir / "summary.md").write_text("\n".join(lines))


def predict_nothing(targets: np.ndarray, slices: dict | None = None) -> dict:
    """The reference that calls nothing off-screen (constant logits, infinite thresholds)."""
    zeros = np.zeros(targets.shape[:2])
    return stage1_metrics(zeros, zeros, targets, np.inf, np.inf, np.inf, slices)
