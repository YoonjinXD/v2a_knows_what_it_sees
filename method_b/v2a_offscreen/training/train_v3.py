"""v3 training (docs/v3_design.md): only the off-screen decoder learns, from the frozen v1 A / V answers.

Inputs are the answers of training/answers.py (cross-fit by default, so every training clip is answered by a v1 run
that never trained on it), the VGGSounder answer key (target: off = audible and not visible) and the class text
embeddings (queries and answer identities). No tokens or GPU-heavy encoders are needed. Train on the train split,
pick the best epoch by val map_off, never touch test. Every epoch is scored on val with eval/metrics.py
(O = σ(z_off), one threshold t_O tuned on val). Writes
  outputs/stage1/<name>/   best.pt, last.pt, config.yaml                                            (git-ignored)
  evaluation/results/<name>/   summary.md, run.json, metrics.jsonl (epoch 0 = untrained), and for the best epoch
                           val_logits.npz (the answers z_a, z_v and v3's z_off), eval.json, per_class.csv
The files match a v1 run with the learned off-screen head, so evaluation/evaluate.py and the notebooks read v3
runs as they are; eval.json's map_off_product is the product rule on the same answers.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from v2a_offscreen.eval.metrics import bce, evaluate
from v2a_offscreen.eval.report import AnswerKey, write_eval
from v2a_offscreen.models.v3 import AnswerDecoder
from v2a_offscreen.training.answers import check_answers, load_answers
from v2a_offscreen.training.augment import MIXUP_RATE
from v2a_offscreen.training.common import git_commit, pick_device, to_plain
from v2a_offscreen.training.losses import LOSS_KINDS, binary_loss
from v2a_offscreen.training.train_v1 import write_summary


def check_config(cfg: dict) -> list[str]:
    """Problems that would stop a v3 run, found before it is queued (method_b/scripts/train_v3.py --check)."""
    problems = check_answers(cfg["answers"])
    if not Path(cfg["embeddings"], "text.npz").exists():
        problems.append(f"no class text embeddings at {cfg['embeddings']}/text.npz (pipeline step 4)")
    if (cfg.get("loss") or {}).get("kind", "bce") not in LOSS_KINDS:
        problems.append(f"loss.kind must be one of {LOSS_KINDS}")
    if set(cfg.get("augment") or {}) - {"mixup"}:
        problems.append("v3's augment takes only mixup")
    return problems


def mix_answers(z_a: torch.Tensor, z_v: torch.Tensor, y: torch.Tensor, alpha: float, rate: float = MIXUP_RATE):
    """Mixup on v3's inputs (augment.mixup = alpha): a random `rate` of the clips is blended with a random partner
    from the batch, answers (logits) and off-screen targets with the same weight λ ~ Beta(alpha, alpha), λ >= 0.5,
    as v1's mixup does with tokens (training/augment.py)."""
    b = z_a.shape[0]
    lam = torch.distributions.Beta(alpha, alpha).sample((b,)).to(z_a.device)
    lam = torch.maximum(lam, 1 - lam)
    lam = torch.where(torch.rand(b, device=z_a.device) < rate, lam, torch.ones_like(lam)).view(b, 1)
    perm = torch.randperm(b, device=z_a.device)
    return (lam * z_a + (1 - lam) * z_a[perm], lam * z_v + (1 - lam) * z_v[perm], lam * y + (1 - lam) * y[perm])


def text_embeddings(cfg: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The class prompts' audio-text and video-text embeddings (C, Dt), as v1's queries (template mean or index)."""
    with np.load(Path(cfg["embeddings"]) / "text.npz", allow_pickle=False) as f:
        ta, tv = f["text_audio"], f["text_video"]
    pick = (lambda a: a.mean(0)) if cfg["template"] == "mean" else (lambda a: a[int(cfg["template"])])
    return (torch.from_numpy(np.ascontiguousarray(pick(ta), dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(pick(tv), dtype=np.float32)))


@torch.no_grad()
def predict_off(model: AnswerDecoder, z_a: torch.Tensor, z_v: torch.Tensor, device, batch_size: int = 256,
                amp: bool = False) -> np.ndarray:
    """v3's off-screen logits (N, C) float32 for answers z_a, z_v (N, C)."""
    model.eval()
    out = []
    for i in range(0, len(z_a), batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            z = model(z_a[i : i + batch_size].to(device), z_v[i : i + batch_size].to(device))
        out.append(z.float().cpu().numpy())
    return np.concatenate(out)


def train_v3(cfg: dict, data_cfg: dict, name: str, limit: int = 0, log=print) -> dict:
    t_start = time.time()
    tc = cfg["train"]
    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])
    device = pick_device()
    amp = device.type == "cuda"

    key = AnswerKey(data_cfg)
    ans = load_answers(cfg["answers"], data_cfg, log=log)
    if limit:
        ans = {s: {k: v[:limit] for k, v in d.items()} for s, d in ans.items()}
    tr, va = ans["train"], ans["val"]
    y_train = key.targets(tr["clips"])
    y_val = key.targets(va["clips"])
    off_train = torch.from_numpy((y_train[..., 0] * (1 - y_train[..., 1])).astype(np.float32))
    off_val = y_val[..., 0] * (1 - y_val[..., 1])
    val_slices = key.slices(va["clips"])
    za_tr, zv_tr = torch.from_numpy(tr["z_a"]), torch.from_numpy(tr["z_v"])
    za_va, zv_va = torch.from_numpy(va["z_a"]), torch.from_numpy(va["z_v"])
    product = evaluate(va["z_a"], va["z_v"], y_val)  # the product rule σ(z_A)(1 − σ(z_V)) on the same answers
    log(f"product rule on these val answers: mAP off {product['map_off']:.3f}, off-screen F1 {product['f1_off']:.3f}")

    text_a, text_v = text_embeddings(cfg)
    rate = float(off_train.mean().clamp(1e-6, 1 - 1e-6))
    mc = cfg["model"]
    model = AnswerDecoder(text_a, text_a, text_v, d_model=mc["d_model"], layers=mc["layers"], heads=mc["heads"],
                          dropout=mc["dropout"], own_answers=bool(mc.get("own_answers", True)),
                          prior_logit=math.log(rate / (1 - rate))).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"device {device}; train {len(tr['clips'])} / val {len(va['clips'])} clips; off-screen rate {rate:.4f}; "
        f"model {n_params / 1e6:.2f}M trainable parameters")

    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    n_train = len(tr["clips"])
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

    def evaluate_val(epoch: int) -> dict:
        z = predict_off(model, za_va, zv_va, device, amp=amp)
        m = evaluate(va["z_a"], va["z_v"], y_val, val_slices, z_off=z)  # thresholds tuned on val
        m.update(epoch=epoch, val_loss_off=bce(z, off_val), map_off_product=product["map_off"],
                 f1_off_product=product["f1_off"])
        m["val_loss"] = m["val_loss_off"]
        return m

    def save(path: Path, epoch: int, m: dict) -> None:
        torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "metrics": to_plain(m)}, path)

    m0 = evaluate_val(0)  # the untrained decoder (class prior only): where the curves start
    m0.update(train_loss=None, lr=0.0, epoch_seconds=0.0, steps=[], losses=[])
    history, best = [m0], None
    with open(res_dir / "metrics.jsonl", "w") as f:
        f.write(json.dumps(to_plain(m0)) + "\n")
    sel = cfg["select_metric"]
    alpha = float((cfg.get("augment") or {}).get("mixup") or 0.0)
    gen = torch.Generator().manual_seed(tc["seed"])
    step = 0
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        t0, losses, curve, window = time.time(), [], [], []
        for idx in torch.randperm(n_train, generator=gen).split(tc["batch_size"]):
            za, zv, y = za_tr[idx].to(device), zv_tr[idx].to(device), off_train[idx].to(device)
            if alpha > 0:
                za, zv, y = mix_answers(za, zv, y, alpha)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(za, zv)
            loss = binary_loss(logits.float(), y, cfg.get("loss")).mean()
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

        m = evaluate_val(epoch)
        m.update(train_loss=float(np.mean(losses)), lr=sched.get_last_lr()[0], epoch_seconds=time.time() - t0,
                 steps=[s for s, _ in curve], losses=[x for _, x in curve])
        history.append(m)
        with open(res_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(to_plain(m)) + "\n")
        improved = best is None or m[sel] > best[sel]
        if improved:
            best = m
            save(out_dir / "best.pt", epoch, m)
        save(out_dir / "last.pt", epoch, m)
        log(f"epoch {epoch:3d} loss {m['train_loss']:.4f} (val {m['val_loss']:.4f}) | val mAP off {m['map_off']:.3f} "
            f"| off-screen F1 {m['f1_off']:.3f}{' *' if improved else ''} [{m['epoch_seconds']:.0f}s]")
    minutes_training = (time.time() - t_start) / 60

    # the best epoch: its val logits, metrics and per-class table, and how well it fits its own training answers
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=True)["model"])
    z_train = predict_off(model, za_tr, zv_tr, device, amp=amp)
    z_val = predict_off(model, za_va, zv_va, device, amp=amp)
    ev = write_eval(res_dir, va["z_a"], va["z_v"], va["clips"], key, z_off=z_val,
                    extra={"epoch": best["epoch"], "answers": cfg["answers"]["source"]})
    seconds = time.time() - t_start
    run = {
        "name": name, "version": cfg["version"], "config": cfg, "trainable_params": n_params,
        "params_by_module": {n: sum(p.numel() for p in mod.parameters()) for n, mod in model.named_children()},
        "clips": {"train": n_train, "val": len(va["clips"])},
        "steps_per_epoch": steps_per_epoch, "best_epoch": best["epoch"], "select_metric": sel,
        "device": str(device) if device.type != "cuda" else torch.cuda.get_device_name(0),
        "minutes_training": round(minutes_training, 2), "minutes_total": round(seconds / 60, 2), "git": git_commit(),
        "answers": cfg["answers"]["source"], "offscreen_rate": rate,
        "train_eval": {"off": {"bce": bce(z_train, off_train.numpy())}},
    }
    (res_dir / "run.json").write_text(json.dumps(to_plain(run), indent=1))
    write_summary(res_dir, run, history, ev)
    return best
