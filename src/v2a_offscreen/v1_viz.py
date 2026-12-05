"""Figures and tables for notebooks/03_v1_av_decoders.ipynb: v1's decoders, how a training run went, its outputs.

Nothing is trained here. The notebook reads what cluster step 6 wrote (results/stage1/<run>/, see
training/train.py), loads the run's checkpoint (outputs/stage1/<run>/best.pt, copied from the cluster) to run the
decoders on one clip, and reuses calib_viz for everything v1 shares with v0 (the sample, calibrations, val).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from v2a_offscreen import calib_viz as cv
from v2a_offscreen import calibration as cb
from v2a_offscreen import explore as ex
from v2a_offscreen.inference.decision import OFF_CODE

HEAD_COLORS = {"A": "#d95f02", "V": "#1b9e77"}


def _plt():
    import matplotlib.pyplot as plt

    return plt


# ------------------------------------------------------------------ the run

def load_run(name: str, results: str | Path = "results/stage1", outputs: str | Path = "outputs/stage1") -> dict:
    """Everything a v1 training run left: run.json, the learning curve, tracked clips, the calibrations, and the
    checkpoint path (None if it has not been copied to this machine)."""
    d = Path(results) / name
    if not (d / "run.json").exists():
        raise FileNotFoundError(f"no v1 run in {d}: run cluster step 6 (bash cluster/06_train.sh {name}), push "
                                "results/ there and git pull here")
    out = {"dir": d, "name": name, "run": json.loads((d / "run.json").read_text()),
           "history": [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()],
           "R": cb.load_results(d / "calib"), "tracked": None}
    if (d / "tracked.npz").exists():
        with np.load(d / "tracked.npz", allow_pickle=False) as f:
            out["tracked"] = {k: f[k] for k in f.files}
            out["tracked"]["clips"] = [str(c) for c in out["tracked"]["clips"]]
    ckpt = Path(outputs) / name / "best.pt"
    out["checkpoint"] = ckpt if ckpt.exists() else None
    return out


def run_header(L: dict) -> None:
    r = L["run"]
    c = r["clips"]
    held = f" · **{c['calib']:,}** train clips held out for the calibrations" if "calib" in c else ""
    ck = (f"checkpoint `{L['checkpoint']}` found" if L["checkpoint"] else
          f"⚠️ no checkpoint at `outputs/stage1/{L['name']}/best.pt`: sections 4a–4b need it (see the top of the notebook)")
    note = f"\n\n> ⚠️ **{r['note']}**" if r.get("note") else ""
    cv._md(f"**{r['version']} run `{L['name']}`** · trained on **{c['train']:,}** train clips{held} · best epoch "
           f"**{r['best_epoch']}** of {r['config']['train']['epochs']} by val `{r['select_metric']}` · "
           f"{r['minutes_total']:.0f} min on {r['device']} · commit {r['git']} · {ck}{note}")


def training_setup(L: dict) -> pd.DataFrame:
    r, cfg = L["run"], L["run"]["config"]
    tc, mc = cfg["train"], cfg["model"]
    c = r["clips"]
    rows = [
        ("data", f"{c['train']:,} train clips (val {c['val']:,}" + (f", {c['calib']:,} held out" if "calib" in c else "")
         + "); each a 10 s clip with its 309 × 2 targets"),
        ("inputs", (f"audio tokens {r['tokens']['audio'][0]} × {r['tokens']['audio'][1]}, video tokens "
                   f"{r['tokens']['video'][0]} × {r['tokens']['video'][1]} (frozen PE-AV, pooled ×{cfg['pool']['audio']}"
                   f" / ×{cfg['pool']['video']} in time)")),
        ("queries", (f"{r['tokens']['queries'][0]} class prompts × {r['tokens']['queries'][1]} "
                    f"({'text_audio for A, text_video for V' if cfg['queries'] == 'head' else 'text [CLS] for both'}; "
                    f"template {cfg['template']}), frozen")),
        ("model", (f"{mc['kind']}: d_model {mc['d_model']}, {mc['layers']} layers, {mc['heads']} heads, dropout "
                  f"{mc['dropout']}; {r['trainable_params'] / 1e6:.1f}M trainable parameters")),
        ("loss", "BCE per (clip, class), averaged; A head + V head"),
        ("optimiser", f"AdamW, lr {tc['lr']:g}, weight decay {tc['weight_decay']:g}, gradient clip {tc['grad_clip']}"),
        ("schedule", (f"{tc['epochs']} epochs × {r['steps_per_epoch']} steps (batch {tc['batch_size']}); linear warm-up "
                     f"{tc['warmup_epochs']} epoch(s), then cosine decay to 0")),
        ("model selection", f"best val `{r['select_metric']}` → epoch {r['best_epoch']}"),
        ("calibrations", "fit on " + L["R"]["meta"].get("fit_on", "?")),
        ("compute", f"{r['device']}, {r['minutes_training']:.1f} min training, {r['minutes_total']:.1f} min total"),
    ]
    return pd.DataFrame(rows, columns=["", "this run"]).set_index("")


# ------------------------------------------------------------------ 2. representation

def plot_architecture(L: dict) -> None:
    """The two decoders as boxes: what goes in, what each block does, what comes out (sizes from this run)."""
    plt = _plt()
    from matplotlib.patches import FancyBboxPatch

    r, mc = L["run"], L["run"]["config"]["model"]
    d, n_layers = mc["d_model"], mc["layers"]
    _fig, ax = plt.subplots(figsize=(13.5, 5.4))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    def box(x, y, w, h, text, color, fs=8.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08", fc=color, ec="0.3",
                                    lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x0, y0, x1, y1, text=""):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "->", "color": "0.3", "lw": 1})
        if text:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.08, text, ha="center", va="bottom", fontsize=7.5, color="0.35")

    for row, (m, tok, q, what, col) in enumerate([
            ("A", "audio", "text_audio", "can I hear it?", HEAD_COLORS["A"]),
            ("V", "video", "text_video", "can I see it?", HEAD_COLORS["V"])]):
        y = 3.05 - 2.75 * row
        t, h = r["tokens"][tok]
        nq, dq = r["tokens"]["queries"]
        box(0.1, y + 1.25, 2.1, 0.85, f"{tok} tokens\n{t} × {h}\n(frozen PE-AV)", "#e8e8e8")
        box(0.1, y, 2.1, 0.85, f"{nq} class queries\n{nq} × {dq}\n({q}, frozen)", "#e8e8e8")
        box(2.6, y + 1.25, 1.8, 0.85, f"LayerNorm + Linear\n→ {t} × {d}", "#f7f7f7")
        box(2.6, y, 1.8, 0.85, f"LayerNorm + Linear\n→ {nq} × {d}", "#f7f7f7")
        arrow(2.2, y + 1.67, 2.6, y + 1.67)
        arrow(2.2, y + 0.42, 2.6, y + 0.42)
        box(5.5, y - 0.05, 3.3, 2.2, f"decoder layer × {n_layers}\n\n1. self-attention: the {nq} queries\n"
            "   look at each other\n2. cross-attention: each query looks\n   over the tokens (where is it?)\n"
            "3. feed-forward", col + "33", fs=8)
        arrow(4.4, y + 1.67, 5.5, y + 1.67, "keys, values")
        arrow(4.4, y + 0.42, 5.5, y + 0.42, "queries")
        box(9.25, y + 0.35, 1.6, 1.3, f"h_k\n{nq} × {d}\none vector\nper class", "#f7f7f7")
        arrow(8.8, y + 1.0, 9.25, y + 1.0)
        box(11.3, y + 0.35, 2.1, 1.3, f"logit_k = ⟨h_k, W q_k + u_k⟩\n/ √{d} + b_k\n\n{m}_k = σ(logit_k)\n"
            f"{m}: {what}", col + "55", fs=8)
        arrow(10.85, y + 1.0, 11.3, y + 1.0)
    ax.text(6.75, 5.45, "v1 = two decoders that never see each other's modality; only these boxes are trained "
            "(PE-AV and the class prompts stay frozen)", ha="center", fontsize=9.5, fontweight="bold")
    plt.show()


def param_table(L: dict) -> pd.DataFrame:
    """Trainable parameters per block, counted on a fresh model with this run's sizes (no checkpoint needed)."""
    import torch

    from v2a_offscreen.models.stage1 import Stage1Model

    r, mc = L["run"], L["run"]["config"]["model"]
    nq, dq = r["tokens"]["queries"]
    model = Stage1Model(torch.zeros(nq, dq), torch.zeros(nq, dq), r["tokens"]["audio"][1], r["tokens"]["video"][1],
                        kind=mc["kind"], d_model=mc["d_model"], layers=mc["layers"], heads=mc["heads"],
                        dropout=mc["dropout"], audio_temporal_conv=mc.get("audio_temporal_conv", False))
    what = {"q_proj": "class query → d_model", "m_proj": "token → d_model",
            "temporal_conv": "residual audio convolution over three time steps",
            "decoder": "decoder layers (self-attention, cross-attention, feed-forward)",
            "class_weight": "readout W (from the class prompt)", "class_offset": "readout u_k (per class)",
            "class_bias": "readout b_k (per class)", "net": "LayerNorm + linear over mean-pooled tokens"}
    rows = []
    for head in ("audio_decoder", "video_decoder"):
        for name, mod in getattr(model, head).named_children():
            rows.append({"decoder": head, "block": name, "what": what.get(name, ""),
                         "params (M)": sum(p.numel() for p in mod.parameters()) / 1e6})
        for name, p in getattr(model, head).named_parameters(recurse=False):
            rows.append({"decoder": head, "block": name, "what": what.get(name, ""), "params (M)": p.numel() / 1e6})
    df = pd.DataFrame(rows)
    df.loc[len(df)] = {"decoder": "total", "block": "", "what": "", "params (M)": df["params (M)"].sum()}
    return df.round({"params (M)": 3}).set_index(["decoder", "block"])


def plot_class_queries(text: dict, classes: list[str], truth: pd.DataFrame, show: list[str] | None = None) -> None:
    """The 309 class queries (PE-AV text embeddings of the prompts) projected to 2-D (PCA): similar classes start
    with similar queries. This clip's labeled classes are marked."""
    plt = _plt()
    codes = cv.answer_key(truth, classes)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, key_, m in [(axes[0], "text_audio", "A"), (axes[1], "text_video", "V")]:
        q = np.asarray(text[key_], np.float64)
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        u, s, _ = np.linalg.svd(q - q.mean(0), full_matrices=False)
        xy = u[:, :2] * s[:2]
        share = s[:2] ** 2 / (s**2).sum()
        cv._scatter_classes(ax, xy[:, 0], xy[:, 1], codes, size=60)
        extra = [classes.index(c) for c in (show or []) if c in classes]
        cv._annotate_labeled(ax, xy[:, 0], xy[:, 1], codes, classes, extra=extra)
        ax.set(xlabel=f"PC 1 ({share[0]:.0%} of variance)", ylabel=f"PC 2 ({share[1]:.0%})",
               title=f"{m} decoder's queries ({key_}): 309 classes in 2-D")
    axes[0].legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    plt.show()


def plot_label_stats(key, clips: list[str], truth: pd.DataFrame, classes: list[str], name: str = "train") -> None:
    """What the decoders learn from: how many labels a clip has, and how unevenly the classes are labeled."""
    plt = _plt()
    t = key.targets(clips)
    codes = cv.answer_key(truth, classes)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.0), gridspec_kw={"width_ratios": [1, 1.8]})
    for j, m in enumerate(cb.MODALITIES):
        per_clip = t[..., j].sum(1)
        axes[0].hist(per_clip, bins=np.arange(-0.5, per_clip.max() + 1.5), alpha=0.6, color=HEAD_COLORS[m],
                     label=f"{m}: {per_clip.mean():.2f} per clip")
        per_class = t[..., j].sum(0)
        order = np.argsort(-per_class, kind="stable")
        axes[1].plot(np.arange(1, len(order) + 1), np.maximum(per_class[order], 0.8), color=HEAD_COLORS[m], lw=1.6,
                     label=f"{m} labels")
        if m == "A":
            pos = {c: k for k, c in enumerate(order)}
            items = [(pos[i] + 1, max(per_class[i], 0.8), classes[i][:26], cv.TRUTH_COLORS[codes[i]])
                     for i in np.flatnonzero(codes != "")]
            for x, y, _, col in items:
                axes[1].scatter([x], [y], s=45, c=col, edgecolor="k", zorder=3)
    axes[0].set(xlabel="labels in a clip", ylabel=f"{name} clips", title=f"{name}: labels per clip")
    axes[0].legend()
    axes[1].set(yscale="log", xlabel="class, sorted by number of A labels", ylabel=f"{name} clips with the label (log)",
                title=f"{name}: a long tail — a few classes have most labels (dots: this clip's classes)")
    cv._place_labels(axes[1], items)
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    plt.show()
    pos_rate = t.mean((0, 1))
    cv._md(f"Positives are rare: **{pos_rate[0]:.2%}** of the {len(clips):,} × {len(classes)} (clip, class) pairs are "
           f"audible and **{pos_rate[1]:.2%}** visible. The loss is plain BCE over all of them.")


# ------------------------------------------------------------------ 3. training

def plot_learning_curves(L: dict) -> None:
    """Losses and val metrics per epoch (epoch 0 = untrained), with the picked epoch marked."""
    plt = _plt()
    h, r = L["history"], L["run"]
    ep = np.array([m["epoch"] for m in h])
    best = r["best_epoch"]
    spe = r["steps_per_epoch"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2))
    ax = axes[0, 0]
    st = [s for m in h for s in m.get("steps", [])]
    ls = [x for m in h for x in m.get("losses", [])]
    ax.plot(np.array(st) / spe, ls, color="0.6", lw=0.9, label="train (running mean over ~1/10 epoch)")
    tr = [(m["epoch"], m["train_loss"]) for m in h if m["train_loss"] is not None]
    ax.plot(*zip(*tr), "o-", color="k", ms=3.5, lw=1.4, label="train, epoch mean (dropout on)")
    ax.plot(ep, [m["val_loss"] for m in h], "s-", color="#e7298a", ms=3.5, lw=1.4, label="val (never trained on)")
    ax.set(yscale="log", xlabel="epoch", ylabel="BCE, A + V (log)", title="loss")
    ax2 = ax.twinx()
    ax2.plot(ep, [m["lr"] for m in h], color="#7570b3", lw=1, ls=":", label="learning rate")
    ax2.set_ylabel("learning rate", color="#7570b3")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5)
    ax = axes[0, 1]
    for m_, col in HEAD_COLORS.items():
        k = m_.lower()
        tr = [(m["epoch"], m[f"train_loss_{k}"]) for m in h if m.get(f"train_loss_{k}") is not None]
        ax.plot(*zip(*tr), "o-", color=col, ms=3, lw=1.2, label=f"train {m_}")
        ax.plot(ep, [m[f"val_loss_{k}"] for m in h], "s--", color=col, ms=3, lw=1.2, label=f"val {m_}")
    ax.set(yscale="log", xlabel="epoch", ylabel="BCE (log)", title="loss per head: A (audio) and V (video)")
    ax.legend(fontsize=7.5, ncol=2)
    ax = axes[1, 0]
    ax.plot(ep, [m["map_a"] for m in h], "o-", color=HEAD_COLORS["A"], ms=3.5, label="mAP A")
    ax.plot(ep, [m["map_v"] for m in h], "o-", color=HEAD_COLORS["V"], ms=3.5, label="mAP V")
    ax.set(xlabel="epoch", ylabel="val", title="val: how well each head ranks clips per class (mAP)")
    ax.legend()
    ax = axes[1, 1]
    ax.plot(ep, [m["offscreen_ap"] for m in h], "o-", color="#d62728", ms=3.5, label="off-screen AP (the task)")
    ax.plot(ep, [m["offscreen_ap_given_audible"] for m in h], "o-", color="#9467bd", ms=3.5,
            label="off-screen AP | audible (the V head's job)")
    ax.set(xlabel="epoch", ylabel="val", title="val: off-screen detection")
    ax.legend()
    for ax in axes.flat:
        ax.axvline(best, color="k", ls="--", lw=0.8)
    axes[1, 1].text(best, axes[1, 1].get_ylim()[0], f" picked: epoch {best}", fontsize=8, va="bottom")
    fig.tight_layout()
    plt.show()


def plot_tracked(L: dict, clip: str, truth: pd.DataFrame, classes: list[str], top: int = 3) -> None:
    """One val clip during training: its labeled classes' A and V probabilities after every epoch."""
    plt = _plt()
    tr = L["tracked"]
    if tr is None or clip not in tr["clips"]:
        have = ", ".join(tr["clips"]) if tr else "none"
        cv._md(f"({clip} was not tracked during training, so there is no per-epoch history for it. Tracked val clips: "
               f"{have}. Set `track.clips` in configs/model/v1_av.yaml to follow another.)")
        return
    k = tr["clips"].index(clip)
    ep = tr["epochs"]
    codes = cv.answer_key(truth, classes)
    th = cb.calibration_of(L["R"]["raw"]).thresholds
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, m, z_all, cut in [(axes[0], "A", tr["z_a"], th["audible_high"]), (axes[1], "V", tr["z_v"],
                                                                               th["visible_high"])]:
        z = z_all[:, k, :].astype(np.float64)
        p = cb.sigmoid(z)
        final = p[list(ep).index(int(tr["best_epoch"]))]
        labeled = np.flatnonzero(codes != "")
        others = [i for i in np.argsort(-final) if codes[i] == ""][:top]
        ends = []
        for i in labeled:
            ax.plot(ep, p[:, i], "o-", ms=3, lw=1.8, color=cv.TRUTH_COLORS[codes[i]])
            ends.append((ep[-1], p[-1, i], classes[i][:26], cv.TRUTH_COLORS[codes[i]]))
        for i in others:
            ax.plot(ep, p[:, i], "--", lw=1.1, color="0.45")
            ends.append((ep[-1], p[-1, i], classes[i][:26] + " (not in clip)", "0.35"))
        rest = np.delete(p, list(labeled) + others, axis=1)
        ax.fill_between(ep, np.quantile(rest, 0.5, axis=1), np.quantile(rest, 0.99, axis=1), color="0.85",
                        label="all other classes: median … 99th percentile")
        ax.axhline(cut, color="k", lw=0.8, ls="-.")
        ax.text(ep[0], cut, f" tuned {m} threshold", fontsize=7.5, va="bottom")
        ax.axvline(int(tr["best_epoch"]), color="k", ls="--", lw=0.8)
        shown = p[:, list(labeled) + others]
        ax.set_yscale("logit")
        ax.set_ylim(max(1e-5, min(shown.min(), np.quantile(rest, 0.5)) * 0.5),
                    float(cb.sigmoid(cb.logit(max(shown.max(), cut)) + 1.0)))
        cv.logit_ticks(ax, "y")
        ax.set_xlim(ep[0] - 0.3, ep[-1] * 1.25 + 1)
        ax.set(xlabel="epoch (0 = untrained)", ylabel=f"{m} probability (logit scale)",
               title=f"{m}: this clip's classes during training")
        cv._place_labels(ax, ends, dx=4.0, width=300.0)
        ax.legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    plt.show()


def plot_fit_gap(L: dict, evs: dict) -> None:
    """Reliability of v1's own probabilities on the clips it trained on, on held-out train clips, and on val:
    a BCE-trained model is honest on its training clips and over-confident elsewhere, which is what calibration
    fitted on held-out clips is for."""
    plt = _plt()
    r = L["run"]
    raw = L["R"]["raw"]
    fit_name = "held-out train clips" if r["calibration_fit_on"] == "calib" else "train clips (again)"
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, m in zip(axes, cb.MODALITIES):
        series = [(f"train clips it was trained on (BCE {r['train_eval'][m]['bce']:.4f})",
                   r["train_eval"][m]["reliability"], "0.55", "s"),
                  (f"{fit_name} (BCE {raw['fit'][m]['loss_raw']:.4f})", raw["fit"][m]["reliability_raw"], "#1f77b4",
                   "o"),
                  (f"val (NLL {evs['raw']['metrics'][f'nll_{m.lower()}']:.4f})", evs["raw"]["reliability"][m], "k", "D")]
        lo = 1.0
        for label, rel, col, mk in series:
            mp, rate, cnt = map(np.asarray, (rel["mean_p"], rel["rate"], rel["count"]))
            ok = (cnt >= 20) & (rate > 0)
            ax.plot(mp[ok], rate[ok], mk + "-", color=col, ms=4.5, lw=1.2, label=f"{label}, ECE {rel['ece']:.4f}")
            lo = min(lo, mp[ok].min() if ok.any() else lo)
        ax.plot([lo, 1], [lo, 1], color="k", lw=0.8, ls="--", label="perfect")
        ax.set(xscale="log", yscale="log", xlabel=f"v1 {m} probability σ(z) (bin mean)",
               ylabel="observed rate of true labels", title=f"{m}: are v1's own probabilities honest?")
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    plt.show()


# ------------------------------------------------------------------ 4. inference on the sample

def load_model(L: dict, device: str = "cpu"):
    """The run's best checkpoint, or None (with instructions) if it is not on this machine."""
    from v2a_offscreen.models.stage1 import load_stage1

    if L["checkpoint"] is None:
        cv._md(f"⚠️ `outputs/stage1/{L['name']}/best.pt` is not on this laptop, so the decoders cannot run here. "
               f"Copy it from the cluster (see the top of the notebook), or keep going: sections 4c onward use the "
               "cluster's val logits for this clip.")
        return None
    model, ckpt = load_stage1(L["checkpoint"], device)
    cv._md(f"Loaded `{L['checkpoint']}`: epoch {ckpt['epoch']}, val off-screen AP {ckpt['metrics']['offscreen_ap']:.3f}.")
    return model


def run_decoders(model, enc: dict, cfg: dict) -> dict:
    """The two decoders on one clip's PE-AV tokens (from ZeroShot.encode): logits and cross-attention maps."""
    import torch

    from v2a_offscreen.data.embeddings import temporal_pool
    from v2a_offscreen.training.train import pad_mask, token_lengths

    pool = cfg["pool"]
    a = temporal_pool(enc["audio_tokens"].astype(np.float32)[None], pool["audio"])
    v = temporal_pool(enc["video_tokens"].astype(np.float32)[None], pool["video"])
    real = np.array([[np.ceil(float(enc["real_samples"]) / 1920), float(enc["real_frames"])]])
    la, lv = token_lengths(real, pool, a.shape[1], v.shape[1])
    dev = next(model.parameters()).device
    a, v = torch.from_numpy(a).to(dev), torch.from_numpy(v).to(dev)
    pa, pv = pad_mask(la, a.shape[1], dev), pad_mask(lv, v.shape[1], dev)
    out = {"len_a": int(la[0]), "len_v": int(lv[0]), "rate_a": 25 / pool["audio"], "rate_v": 30 / pool["video"]}
    if hasattr(model.audio_decoder, "forward_with_attention"):
        za, att_a = model.audio_decoder.forward_with_attention(model.q_audio, a, pa)
        zv, att_v = model.video_decoder.forward_with_attention(model.q_video, v, pv)
        out["attn_a"] = np.stack([x[0].cpu().numpy() for x in att_a])  # (layers, C, T)
        out["attn_v"] = np.stack([x[0].cpu().numpy() for x in att_v])
    else:  # the linear baseline has no attention
        with torch.no_grad():
            res = model(a, v, pa, pv)
        za, zv = res["audible"], res["visible"]
    out["z_a"], out["z_v"] = za[0].detach().cpu().numpy().astype(np.float64), zv[0].detach().cpu().numpy().astype(
        np.float64)
    return out


def plot_attention(sample: dict, cfg: dict, clip: str, truth: pd.DataFrame, classes: list[str], top: int = 2,
                   layer: int = -1) -> None:
    """Where each class query looks: the last decoder layer's cross-attention over time, under what you hear
    (A decoder, audio tokens) and what you see (V decoder, video frames)."""
    plt = _plt()
    if "attn_a" not in sample:
        cv._md("(This model has no attention: it is the mean-pool linear baseline.)")
        return
    import torch
    import torchaudio

    from v2a_offscreen.data.media import load_audio, load_frames

    codes = cv.answer_key(truth, classes)
    d = ex.clip_dir(cfg, clip)
    sr = 16_000
    wav, _ = load_audio(d / "audio.wav", sample_rate=sr)
    frames, _ = load_frames(d / "video.mp4", fps=1)
    labeled = list(np.flatnonzero(codes != ""))
    rows_a = labeled + [i for i in np.argsort(-sample["z_a"]) if i not in labeled][:top]
    rows_v = labeled + [i for i in np.argsort(-sample["z_v"]) if i not in labeled][:top]
    fig = plt.figure(figsize=(13, 3.2 + 0.32 * (len(rows_a) + len(rows_v)) + 2.6))
    hr = [1.3, 0.3 * len(rows_a) + 0.4, 1.0, 0.3 * len(rows_v) + 0.4]
    gs = fig.add_gridspec(4, 2, height_ratios=hr, width_ratios=[40, 1], hspace=0.45, wspace=0.02)
    seconds = 10.0
    ax = fig.add_subplot(gs[0, 0])
    mel = torchaudio.transforms.MelSpectrogram(sr, n_fft=2048, hop_length=160, n_mels=80)(torch.from_numpy(wav))
    ax.imshow(10 * np.log10(mel.numpy() + 1e-10), origin="lower", aspect="auto", cmap="magma",
              extent=[0, len(wav) / sr, 0, 80])
    ax.set(xlim=(0, seconds), ylabel="mel bin", title="what you hear")
    ax.set_xticklabels([])
    ax.grid(False)

    def heat(gs_row, att, rows, rate, n_real, name):
        axh = fig.add_subplot(gs[gs_row, 0])
        w = att[layer][rows][:, :n_real]
        w = w / np.maximum(w.max(1, keepdims=True), 1e-12)
        im = axh.imshow(w, aspect="auto", cmap="viridis", vmin=0, vmax=1, extent=[0, n_real / rate, len(rows), 0],
                        interpolation="nearest")
        axh.set_yticks(np.arange(len(rows)) + 0.5,
                       [f"{classes[i][:30]}{'' if codes[i] else ' (not in clip)'}" for i in rows], fontsize=8)
        for tick, i in zip(axh.get_yticklabels(), rows):
            tick.set_color(cv.TRUTH_COLORS.get(codes[i], "0.35"))
        axh.set(xlim=(0, seconds), title=f"{name} decoder: where each class query looks (last layer's "
                                         "cross-attention, each row scaled to its max)")
        axh.grid(False)
        fig.colorbar(im, cax=fig.add_subplot(gs[gs_row, 1]), label="attention / row max")
        return axh

    axa = heat(1, sample["attn_a"], rows_a, sample["rate_a"], sample["len_a"], "A")
    axa.set_xticklabels([])
    ax = fig.add_subplot(gs[2, 0])
    strip = np.concatenate(list(frames[:10]), axis=1)
    ax.imshow(strip, aspect="auto", extent=[0, min(len(frames), 10), 1, 0])
    ax.set(xlim=(0, seconds), title="what you see (one frame per second)")
    ax.set_yticks([])
    ax.set_xticklabels([])
    ax.grid(False)
    axv = heat(3, sample["attn_v"], rows_v, sample["rate_v"], sample["len_v"], "V")
    axv.set_xlabel("seconds")
    plt.show()


def compare_versions(R0: dict, z0: tuple, R1: dict, z1: tuple, truth: pd.DataFrame, classes: list[str]):
    """Decisions on this clip: every rule of v0 and of v1, for the labeled classes and anything called off-screen."""
    codes = cv.answer_key(truth, classes)
    dec = {}
    for tag, R, (za, zv) in (("v0", R0, z0), ("v1", R1, z1)):
        for m in cv.methods_in(R):
            dec[cv.label(f"{tag} · ", cv.title(R, m))] = cb.calibration_of(R[m]).decide(za[None], zv[None])[0]
    called = set()
    for d in dec.values():
        called |= set(np.flatnonzero(d == OFF_CODE))
    rows = list(dict.fromkeys([*np.flatnonzero(codes != ""), *sorted(called, key=lambda i: -z1[0][i])]))
    df = pd.DataFrame({"class": [classes[i] for i in rows], "answer key": [cv.TRUTH_NAMES[codes[i]] for i in rows]})
    for name, d in dec.items():
        df[name] = [cv.DECISIONS[d[i]] for i in rows]
    return (df.style.hide(axis="index")
            .apply(lambda col: [f"background-color: {cv.DECISION_COLORS[v]}" for v in col], subset=list(dec)))


def calib_params(R: dict) -> pd.DataFrame:
    """What each calibration fitted on v1's logits."""
    rows = []
    for m in cv.methods_in(R):
        p, t = R[m]["calibration"]["params"], R[m]["calibration"]["thresholds"]
        if m in ("global", "clip_norm"):
            x = "ẑ" if m == "clip_norm" else "z"
            fit = {mod: f"σ({p[mod]['a']:.3f}·{x} {p[mod]['b']:+.3f})" for mod in cb.MODALITIES}
        elif m == "per_class":
            fit = {mod: f"λ = {p[mod]['strength']:g}; a_c in [{np.min(p[mod]['a']):.2f}, {np.max(p[mod]['a']):.2f}]"
                   for mod in cb.MODALITIES}
        else:
            fit = {mod: "—" for mod in cb.MODALITIES}
        rule = (f"top {t['top_k']} in A; off-screen if V rank > {t['v_rank']}" if m == "rank" else
                f"A ≥ {t['audible_high']:.3g}, V < {t['visible_high']:.3g}")
        rows.append({"method": cv.title(R, m), "A": fit["A"], "V": fit["V"], "tuned rule (val)": rule})
    return pd.DataFrame(rows).set_index("method")


# ------------------------------------------------------------------ 6. all val clips, v0 vs v1

def versions_metrics(R0: dict | None, R1: dict, evs0: dict | None = None, evs1: dict | None = None):
    rows = metric_rows_all(R0, R1, evs0, evs1)
    return cv.style_metrics(rows, highlight=cv.label("v1 · ", cv.title(R1, "raw")))


def metric_rows_all(R0, R1, evs0=None, evs1=None) -> dict:
    rows = {}
    if R0 is not None:
        rows.update(cv.metric_rows(R0, evs0, prefix="v0 · "))
    rows.update(cv.metric_rows(R1, evs1, prefix="v1 · "))
    return rows


def plot_versions_pr(V0, R0, V1, R1) -> None:
    """Off-screen precision-recall on val: every v1 rule (solid) and v0's best rule (dashed)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 5.4))
    cv.plot_offscreen_pr(V1, R1, ax=ax, prefix="v1 · ")
    if R0 is not None and V0 is not None:
        best = max(cv.methods_in(R0), key=lambda m: R0[m]["val"]["metrics"]["offscreen_ap"])
        cv.plot_offscreen_pr(V0, {"meta": R0["meta"], best: R0[best]}, ax=ax, prefix="v0 · ", ls="--")
    off = ((V1.targets[..., 0] > 0.5) & (V1.targets[..., 1] < 0.5)).mean()
    ax.axhline(off, color="k", ls=":", lw=0.8)
    ax.text(0.99, off, f"chance {off:.3f}", ha="right", va="bottom", fontsize=7.5)
    ax.set(xlabel="recall of off-screen pairs", ylabel="precision", xlim=(0, 1), ylim=(0, 1),
           title="off-screen pairs on val: v1 (solid) vs v0's best (dashed); ★ = tuned rule")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    plt.show()


def plot_per_class_ap(R0: dict, R1: dict, highlight: list[str], m0: str = "raw", m1: str = "raw") -> pd.DataFrame:
    """Per-class AP on val, v0 against v1: which classes did training help, which did it not?"""
    plt = _plt()
    a = pd.read_csv(Path(R0["dir"]) / "per_class_ap.csv").set_index("class")
    b = pd.read_csv(Path(R1["dir"]) / "per_class_ap.csv").set_index("class")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    out = {}
    for ax, mod, col in [(axes[0], "A", "ap_a"), (axes[1], "V", "ap_v")]:
        x, y = a[f"{col}[{m0}]"], b[f"{col}[{m1}]"]
        n = b["n_audible" if mod == "A" else "n_visible"]
        ok = x.notna() & y.notna()
        ax.scatter(x[ok], y[ok], s=6 + 4 * np.sqrt(n[ok]), c=HEAD_COLORS[mod], alpha=0.45, edgecolor="k", lw=0.3)
        ax.plot([0, 1], [0, 1], color="k", lw=0.8, ls="--")
        items = [(x[c], y[c], c[:26], "#d62728") for c in dict.fromkeys(highlight) if c in x.index and ok[c]]
        for xx, yy, _, _ in items:
            ax.scatter([xx], [yy], s=60, c="#d62728", edgecolor="k", zorder=3)
        ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel=f"v0 AP ({cv.title(R0, m0)})", ylabel=f"v1 AP ({cv.title(R1, m1)})",
               title=f"{mod}: per-class AP on val ({int((y[ok] > x[ok]).sum())} of {int(ok.sum())} classes above the "
                     "diagonal)")
        cv._place_labels(ax, items)
        out[mod] = (y - x)[ok]
    fig.text(0.5, -0.01, "marker size ~ val clips with the label; above the diagonal = v1 better", ha="center",
             fontsize=8.5)
    fig.tight_layout()
    plt.show()
    gain = pd.DataFrame({"A gain": out["A"], "V gain": out["V"]})
    return pd.concat([gain.nlargest(5, "A gain"), gain.nsmallest(5, "A gain")]).round(3)


SLICES = {"voice_over": "voice-over", "background_music": "background music", "static_image": "static image",
          "no_flags": "none of these"}


def slices_table(R0: dict | None, R1: dict) -> pd.DataFrame:
    """Off-screen AP on the clip slices (voice-over and background music are typical off-screen sounds)."""
    rows = {}
    for tag, R in (("v0", R0), ("v1", R1)):
        if R is None:
            continue
        for m in cv.methods_in(R):
            met = R[m]["val"]["metrics"]
            rows[cv.label(f"{tag} · ", cv.title(R, m))] = {name: met.get(f"offscreen_ap[{k}]")
                                                          for k, name in SLICES.items()}
    df = pd.DataFrame(rows).T.astype(float)
    filled = [c for c in df.columns if df[c].notna().any()]  # a slice with no off-screen pairs has no AP
    return df.style.format("{:.3f}", na_rep="–").background_gradient(axis=0, cmap="Greens", subset=filled)
