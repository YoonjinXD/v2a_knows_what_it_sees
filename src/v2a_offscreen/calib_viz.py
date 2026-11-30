"""Figures and tables for the team notebooks: 02_v0_zero_shot.ipynb, and the shared parts of 03_v1_av_decoders.

Nothing is fitted here. The notebooks only read what the cluster wrote (calibration.write_results: fitted
parameters, how the fit went, val logits; for v0 in results/stage1/v0_calib/<encoder>/, for v1 in
results/stage1/<run>/calib/) and run PE-AV on one clip on this machine. Every val figure is recomputed from the
val logits with the same code as the cluster (calibration.evaluate), and checked against the numbers it wrote.
R below is what calibration.load_results returns; R[m]["title"] names method m for that run.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from v2a_offscreen import calibration as cb
from v2a_offscreen import explore as ex
from v2a_offscreen.inference.decision import ABSENT_CODE, OFF_CODE, ON_CODE, UNCERTAIN_CODE

TRUTH_COLORS = {"A": "#d62728", "AV": "#2ca02c", "V": "#1f77b4"}
TRUTH_NAMES = {"A": "off-screen (A only)", "AV": "on-screen (AV)", "V": "silent source (V only)", "": "not in clip"}
DECISIONS = {ON_CODE: "on-screen", OFF_CODE: "OFF-SCREEN", ABSENT_CODE: "absent", UNCERTAIN_CODE: "uncertain"}
DECISION_COLORS = {"on-screen": "#c7e9c0", "OFF-SCREEN": "#fcbba1", "absent": "#f0f0f0", "uncertain": "#fdd49e"}
METHOD_COLORS = {"raw": "#7f7f7f", "rank": "#9467bd", "global": "#1f77b4", "per_class": "#ff7f0e",
                 "clip_norm": "#17becf"}
SPEECH = ["male speech, man speaking", "female speech, woman speaking", "child speech, kid speaking"]
ALL_METHODS = (cb.REFERENCE, *cb.METHODS)


def style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 110, "font.size": 9.5, "axes.titlesize": 10.5,
        "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
        "axes.spines.right": False, "legend.fontsize": 8.5, "legend.frameon": False,
    })


def _plt():
    import matplotlib.pyplot as plt

    return plt


def _display(*objs) -> None:
    from IPython.display import display

    display(*objs)


def _md(text: str) -> None:
    from IPython.display import Markdown

    _display(Markdown(text))


def title(R: dict, m: str) -> str:
    """Display name of method m in these results ("raw" differs between v0 and v1)."""
    return R[m]["title"] if m in R else cb.TITLES[m]


def methods_in(R: dict) -> list[str]:
    return [m for m in ALL_METHODS if m in R]


def label(prefix: str, name: str) -> str:
    """prefix + name, without saying the version twice ("v1 · " + "v1 σ(z)" -> "v1 · σ(z)")."""
    tag = prefix.strip(" ·")
    if tag and name.startswith(tag + " "):
        name = name[len(tag) + 1:]
    return prefix + name


LOGIT_TICKS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 0.9, 0.99, 0.999)
SPARSE_LOGIT_TICKS = (1e-6, 1e-4, 1e-2, 0.5, 0.99)


def logit_ticks(ax, which: str = "both", sparse: bool = False) -> None:
    """Plain probability labels (0.001, 0.5, 0.99) on logit-scaled axes; call after the limits are set."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    for name in ("x", "y") if which == "both" else (which,):
        axis = getattr(ax, f"{name}axis")
        lo, hi = sorted(getattr(ax, f"get_{name}lim")())
        ticks = SPARSE_LOGIT_TICKS if sparse and name == "x" else LOGIT_TICKS
        axis.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}" if v < 1e-3 else f"{v:g}"))


# ------------------------------------------------------------------ header and the sample

def results_header(R: dict) -> None:
    """Which results the notebook shows."""
    m = R["meta"]
    note = f"\n\n> ⚠️ **{m['note']}**" if m.get("note") else ""
    fit_on = m.get("fit_on", f"{m['train_clips']:,} train clips")
    prompts = f" · prompts: mean of {len(m['templates'])} templates" if m.get("templates") else ""
    _md(f"**{m.get('model', m.get('encoder', '?'))}** · calibrations fitted on **{fit_on}**, thresholds tuned and "
        f"evaluated on **{m['val_clips']:,} val** clips · encoder `{m.get('encoder')}`{prompts} · results "
        f"`{R['dir']}` (created {m['created']}, commit {m.get('git', '?')}){note}")


def answer_key(truth: pd.DataFrame, classes: list[str]) -> np.ndarray:
    """(C,) modality code per class for one clip: "A", "AV", "V" or ""."""
    kind = dict(zip(truth["class"], truth["modality"]))
    return np.array([kind.get(c, "") for c in classes])


def candidates(key, clips: list[str], n: int = 12, seed: int = 0) -> pd.DataFrame:
    """Clips with both an off-screen (A) and an on-screen (AV) sound: good samples to try."""
    good = []
    for c in clips:
        mods = set(key._by_clip[c]["modality"])
        if {"A", "AV"} <= mods:
            good.append(c)
    rng = np.random.default_rng(seed)
    pick = [str(c) for c in rng.choice(good, size=min(n, len(good)), replace=False)] if good else []
    return ex.overview(key, pick)


def show_clip(cfg: dict, key, clip: str, n_frames: int = 6) -> pd.DataFrame:
    """Frames, log-mel spectrogram, an audio player and the answer key of one clip. Returns the answer key."""
    import torch
    import torchaudio
    from IPython.display import Audio

    from v2a_offscreen.data.media import load_audio, load_frames

    plt = _plt()
    d = ex.clip_dir(cfg, clip)
    truth = ex.labels_of(key, clip)
    flags = [k.replace("_", " ") for k, v in ex.flags_of(key, clip).items() if v]
    _md(f"**{clip}** · original VGGSound label: *{key.original.get(clip, '?')}* · clip flags: "
        f"{', '.join(flags) or 'none'}")
    frames, _ = load_frames(d / "video.mp4", fps=2)
    sr = 16_000
    wav, _ = load_audio(d / "audio.wav", sample_rate=sr)
    fig = plt.figure(figsize=(12, 4.4))
    gs = fig.add_gridspec(2, n_frames, height_ratios=[1, 1.1], hspace=0.3)
    for j, i in enumerate(np.linspace(0, len(frames) - 1, n_frames).round().astype(int)):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(frames[i])
        ax.set_title(f"{i / 2:.1f} s", fontsize=8.5, fontweight="normal")
        ax.axis("off")
    ax = fig.add_subplot(gs[1, :])
    mel = torchaudio.transforms.MelSpectrogram(sr, n_fft=2048, hop_length=160, n_mels=80)(torch.from_numpy(wav))
    ax.imshow(10 * np.log10(mel.numpy() + 1e-10), origin="lower", aspect="auto", cmap="magma",
              extent=[0, len(wav) / sr, 0, 80])
    ax.set(xlabel="seconds", ylabel="mel bin", title="what you hear: log-mel spectrogram of the 16 kHz audio")
    ax.grid(False)
    fig.suptitle("what you see: frames (squashed to 336×336 for PE-AV)", y=0.99, fontsize=10.5, fontweight="bold")
    plt.show()
    _display(Audio(filename=str(d / "audio.wav")))
    _display(style_truth(truth))
    return truth


def style_truth(truth: pd.DataFrame):
    t = truth[["class", "modality"]].copy()
    t["meaning"] = t["modality"].map(TRUTH_NAMES)
    return t.style.apply(lambda col: [f"background-color: {TRUTH_COLORS[m]}33" for m in t["modality"]],
                         subset=["modality", "meaning"]).hide(axis="index")


# ------------------------------------------------------------------ 2. representation

def plot_encoder_outputs(enc: dict, dims: int = 96, pooled: bool = True) -> None:
    """Tokens (what v1 reads) and, if pooled, the pooled embeddings (what v0 reads) for one clip."""
    plt = _plt()
    if pooled:
        fig, axes = plt.subplots(2, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [3.2, 1]})
    else:
        fig, axes = plt.subplots(2, 1, figsize=(12, 5.4), squeeze=False)
    for row, (tok, emb, name, rate) in enumerate([("audio_tokens", "audio_emb", "audio", 25),
                                                  ("video_tokens", "video_emb", "video", 30)]):
        x = enc[tok].astype(np.float32)
        xs = (x - x.mean(0)) / (x.std(0) + 1e-6)
        ax = axes[row, 0]
        ax.imshow(xs[:, :dims].T, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3,
                  extent=[0, len(x) / rate, dims, 0], interpolation="nearest")
        ax.set(title=f"{name} tokens: {x.shape[0]} × {x.shape[1]} ({rate} per second) — first {dims} dims, "
                     "each standardised over time", xlabel="seconds", ylabel="dimension")
        ax.grid(False)
        if not pooled:
            continue
        e = enc[emb].astype(np.float32)
        ax = axes[row, 1]
        ax.imshow(e.reshape(32, 32), cmap="RdBu_r", vmin=-np.abs(e).max(), vmax=np.abs(e).max())
        ax.set_title(f"pooled {name}_emb: 1024 numbers\n(shown 32×32), length |e| = {np.linalg.norm(e):.2f}",
                     fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    plt.show()


def plot_logits(z_a: np.ndarray, z_v: np.ndarray, truth: pd.DataFrame, classes: list[str], top: int = 15,
                titles: tuple[str, str] = ("A: audio_emb · text_audio(class)", "V: video_emb · text_video(class)"),
                xlabel: str = "logit z = emb · text · scale + bias") -> None:
    """The 309 numbers a version outputs: the top classes by logit, plus every labeled class, for A and V."""
    plt = _plt()
    codes = answer_key(truth, classes)
    labeled = [i for i, c in enumerate(codes) if c]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.27 * (top + len(labeled)) + 1.6))
    for ax, z, title in [(axes[0], z_a, titles[0]), (axes[1], z_v, titles[1])]:
        order = np.argsort(-z)
        rank = np.empty(len(z), int)
        rank[order] = np.arange(1, len(z) + 1)
        shown = list(order[:top])
        extra = sorted([i for i in labeled if i not in shown], key=lambda i: rank[i])
        rows = shown + extra
        y = np.arange(len(rows)) + np.array([0] * len(shown) + [0.6] * len(extra))
        base = z.min() - 0.3
        colors = [TRUTH_COLORS.get(codes[i], "#c7c7c7") for i in rows]
        ax.barh(y, z[rows] - base, left=base, color=colors, height=0.8)
        for yy, i in zip(y, rows):
            ax.text(z[i] + 0.05, yy, f"σ(z) = {cb.sigmoid(z[i]):.1e}", va="center", fontsize=7.5, color="0.3")
        ax.set_yticks(y, [f"{rank[i]:>3}. {classes[i][:34]}" for i in rows], fontsize=8)
        ax.invert_yaxis()
        if extra:
            ax.axhline(len(shown) - 0.2, color="0.5", lw=0.8, ls=":")
        ax.set_xlim(base, z.max() + 1.6)
        ax.set(xlabel=xlabel, title=title)
        ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=TRUTH_COLORS[k]) for k in ("A", "AV", "V")]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#c7c7c7"))
    fig.legend(handles, [TRUTH_NAMES[k] for k in ("A", "AV", "V", "")], loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"top {top} of 309 classes by logit (number = rank in this clip); labeled classes below the line",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    plt.show()


def _place_labels(ax, items, dx: float = 4.0, width: float = 110.0) -> None:
    """Write (x, y, text, color) labels next to their points, nudging each one down while it would overlap a
    label already placed. Call it after the axes' scales and limits are final: it works in screen points."""
    ax.get_xlim(), ax.get_ylim()  # settle autoscaling
    pts = 72 / ax.figure.dpi
    items = sorted(items, key=lambda it: -ax.transData.transform((it[0], it[1]))[1])
    placed = []
    for x, y, text, color in items:
        px, py = ax.transData.transform((x, y)) * pts
        dy = 3.0
        while any(abs(py + dy - qy) < 9 and -width < px - qx < width for qx, qy in placed):
            dy -= 9
        placed.append((px, py + dy))
        ax.annotate(text, (x, y), fontsize=7.5, xytext=(dx, dy), textcoords="offset points", color=color,
                    va="center" if dx < 0 else "baseline",
                    arrowprops={"arrowstyle": "-", "color": "0.6", "lw": 0.5} if dy < 0 else None)


def _annotate_labeled(ax, x, y, codes, classes, extra=()):
    """Name the labeled classes (and `extra`) of this clip next to their points."""
    idx = set(np.flatnonzero(codes != "")) | {int(i) for i in extra}
    _place_labels(ax, [(x[i], y[i], classes[i][:28], TRUTH_COLORS.get(codes[i], "0.35")) for i in idx])


def _scatter_classes(ax, x, y, codes, size=55):
    ax.scatter(x[codes == ""], y[codes == ""], s=7, c="#c7c7c7", label=TRUTH_NAMES[""], zorder=2)
    for k in ("AV", "A", "V"):
        sel = codes == k
        if sel.any():
            ax.scatter(x[sel], y[sel], s=size, c=TRUTH_COLORS[k], edgecolor="k", lw=0.6, label=TRUTH_NAMES[k],
                       zorder=4)


def plot_rank_view(cal: cb.Calibration, z_a, z_v, truth, classes) -> pd.DataFrame:
    """Rank method: the logits become positions 1..309; how far apart they were is thrown away."""
    plt = _plt()
    codes = answer_key(truth, classes)
    t = cal.thresholds
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    out = {}
    for ax, z, m, cut, what in [(axes[0], z_a, "A", t.get("top_k"), "audible if rank ≤ {}"),
                                (axes[1], z_v, "V", t.get("v_rank"), "visible if rank ≤ {}")]:
        r = cb.ranks_within_clip(z[None])[0]
        order = np.argsort(r)
        ax.plot(r[order], z[order], color="0.75", lw=1, zorder=1)
        _scatter_classes(ax, r.astype(float), z, codes)
        if cut:
            ax.axvline(cut + 0.5, color="k", ls="--", lw=1)
            ax.text(cut + 0.6, z.max(), what.format(cut) + " (tuned on val)", fontsize=8, va="top")
        ax.set_xscale("log")
        ax.set(xlabel=f"{m} rank within this clip (1 = best, log scale)", ylabel=f"logit z ({m})",
               title=f"{m}: 309 logits → 309 ranks")
        _annotate_labeled(ax, r, z, codes, classes)
        out[f"{m} rank"] = r
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    plt.show()
    lab = np.flatnonzero(codes != "")
    return pd.DataFrame({"class": [classes[i] for i in lab], "answer key": codes[lab],
                         "A logit": z_a[lab].round(2), "A rank": out["A rank"][lab],
                         "V logit": z_v[lab].round(2), "V rank": out["V rank"][lab]}).sort_values("A rank")


def plot_score_map(cal: cb.Calibration, z_a, z_v, truth, classes, show_classes: list[str] | None = None) -> None:
    """Platt methods: the fitted map from the method's input (z or ẑ) to a probability, with this clip's 309
    classes on it. per_class draws one curve per labeled class (and show_classes) next to the global one."""
    plt = _plt()
    codes = answer_key(truth, classes)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, z, m in [(axes[0], z_a, "A"), (axes[1], z_v, "V")]:
        x = cal.transformed_input(z[None])[0]
        s = cal.score(z[None], m)[0]
        xs = np.linspace(x.min() - 0.5, x.max() + 0.8, 300)
        p = cal.params[m]
        if cal.method == "per_class":
            g = p["global"]
            ax.plot(xs, cb.sigmoid(g["a"] * xs + g["b"]), color="k", ls="--", lw=1.2, label="global Platt")
            names = [classes[i] for i in np.flatnonzero(codes != "")] + list(show_classes or [])
            ends = []
            for name in dict.fromkeys(names):
                i = classes.index(name)
                col = TRUTH_COLORS.get(codes[i], "0.4")
                ys = cb.sigmoid(p["a"][i] * xs + p["b"][i])
                ax.plot(xs, ys, color=col, lw=1.3, alpha=0.85)
                k = int(np.flatnonzero(ys <= 0.98)[-1]) if (ys <= 0.98).any() else 0  # where it leaves the plot
                ends.append((xs[k], ys[k], name[:24], col))
        else:
            ax.plot(xs, cb.sigmoid(p["a"] * xs + p["b"]), color=METHOD_COLORS[cal.method], lw=2,
                    label=f"fitted: sigmoid({p['a']:.2f}·x {p['b']:+.2f})")
        if cal.method in ("global", "per_class"):
            ax.plot(xs, cb.sigmoid(xs), color="0.5", ls=":", lw=1.5, label="uncalibrated: sigmoid(z)")
        _scatter_classes(ax, x, s, codes, size=45)
        th = cal.thresholds.get("audible_high" if m == "A" else "visible_high")
        if th:
            ax.axhline(th, color="k", lw=0.8, ls="-.")
            ax.text(xs[0], th, f" tuned threshold {th:.3g}", fontsize=7.5, va="bottom")
        ax.set_yscale("logit")
        ax.set_ylim(max(1e-6, min(s.min(), 1e-4) * 0.5), 0.995)
        logit_ticks(ax, "y")
        xlabel = "ẑ = (z − clip mean) / clip std" if cal.method == "clip_norm" else "logit z"
        ax.set(xlabel=f"{xlabel} ({m})", ylabel=f"calibrated {m} probability (logit scale)",
               title=f"{m}: input → probability")
        if cal.method == "per_class":
            _place_labels(ax, ends, dx=3.0, width=400.0)  # curve names at the right end
        else:
            _annotate_labeled(ax, x, s, codes, classes)
    axes[0].legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    plt.show()


def plot_zscore_view(z_a, z_v, truth, classes, val_z: tuple[np.ndarray, np.ndarray], n_other: int = 4,
                     seed: int = 0) -> None:
    """clip_norm: every clip's 309 logits sit at a different height and spread; z-scoring lines them up."""
    plt = _plt()
    codes = answer_key(truth, classes)
    rng = np.random.default_rng(seed)
    others = rng.choice(len(val_z[0]), size=n_other, replace=False)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    for row, (z, zv_all, m) in enumerate([(z_a, val_z[0], "A"), (z_v, val_z[1], "V")]):
        for col, norm in enumerate([False, True]):
            ax = axes[row, col]
            f = cb.zscore_within_clip if norm else (lambda x: x)
            for k, j in enumerate(others):
                ax.hist(f(zv_all[j][None])[0], bins=40, histtype="step", color=f"C{k + 4}", alpha=0.7, lw=1,
                        label="another val clip" if k == 0 else None)
            x = f(z[None])[0]
            ax.hist(x, bins=40, histtype="stepfilled", color="0.3", alpha=0.35, label="this clip")
            ymax = ax.get_ylim()[1]
            for i in np.flatnonzero(codes != ""):
                ax.plot([x[i], x[i]], [0, ymax * 0.25], color=TRUTH_COLORS[codes[i]], lw=2)
            ax.set(xlabel="ẑ (z-scored within each clip)" if norm else "logit z",
                   ylabel="classes", title=f"{m}: {'after' if norm else 'before'} z-scoring")
            if row == 0 and col == 0:
                ax.legend(fontsize=7.5, loc="upper left")
        ax = axes[row, 2]
        ax.scatter(zv_all.mean(1), zv_all.std(1), s=5, c="0.6", label="val clips")
        ax.scatter(z.mean(), z.std(), s=120, marker="*", c="k", label="this clip", zorder=3)
        ax.set(xlabel="clip mean of z", ylabel="clip std of z", title=f"{m}: every clip has its own offset/spread")
        if row == 0:
            ax.legend(fontsize=7.5)
    fig.text(0.5, -0.01, "coloured ticks: this clip's labeled classes (red = off-screen, green = on-screen, "
             "blue = silent source)", ha="center", fontsize=8.5)
    fig.tight_layout()
    plt.show()


# ------------------------------------------------------------------ 3. training (fit) diagnostics

def _hist_line(ax, h, label_pos="true label", label_neg="not a label"):
    """Density histograms of true labels vs the rest, on a log axis (empty bins left out)."""
    e = np.asarray(h["edges"])
    w = np.diff(e)
    dens_all = []
    for key_, col, lab in [("neg", "0.55", label_neg), ("pos", "#d62728", label_pos)]:
        n = np.asarray(h[key_], float)
        dens = n / max(n.sum(), 1) / w
        dens_all.append(dens)
        ax.stairs(np.where(dens > 0, dens, np.nan), e, fill=True, alpha=0.35, color=col,
                  label=f"{lab} ({int(n.sum()):,} pairs)")
    pos = np.concatenate(dens_all)
    pos = pos[pos > 0]
    ax.set_yscale("log")
    if len(pos):
        ax.set_ylim(pos.min() / 2, pos.max() * 3)
    ax.set_ylabel("share of pairs per unit (log)")


def plot_training_data(rec: dict, cal: cb.Calibration) -> None:
    """What the fit sees on train: the method's input for true labels vs everything else, and the fitted map."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    for ax, m in zip(axes, cb.MODALITIES):
        d = rec["fit"][m]
        h = d["histogram"]
        _hist_line(ax, h)
        e = np.asarray(h["edges"])
        xs = np.linspace(e[0], e[-1], 200)
        ax2 = ax.twinx()
        p = cal.params[m]
        if cal.method == "per_class":
            p = p["global"]
            ax2.plot(xs, cb.sigmoid(p["a"] * xs + p["b"]), color="k", ls="--", lw=1.5, label="global fit (prior)")
        else:
            ax2.plot(xs, cb.sigmoid(p["a"] * xs + p["b"]), color=METHOD_COLORS[cal.method], lw=2.2,
                     label="fitted probability")
        if cal.method in ("global", "per_class"):
            ax2.plot(xs, cb.sigmoid(xs), color="0.4", ls=":", lw=1.5, label="raw sigmoid(z)")
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("probability")
        ax2.grid(False)
        ax2.spines["right"].set_visible(True)
        xlabel = "ẑ (z-scored within clip)" if cal.method == "clip_norm" else "logit z"
        ax.set(xlabel=xlabel, title=f"{m} on train: base rate {d['base_rate']:.2%} of (clip, class) pairs")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5)
    fig.tight_layout()
    plt.show()


def plot_fit_history(rec: dict, cal: cb.Calibration) -> pd.DataFrame:
    """Newton's method on the train BCE: the loss per step, and the curve after each step."""
    plt = _plt()
    trajectory = "a" in rec["fit"]["A"]["history"][0]  # per_class: one curve per class, no single trajectory
    if trajectory:
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), gridspec_kw={"width_ratios": [1, 1.3, 1.3]})
    else:
        fig, ax0 = plt.subplots(figsize=(5.5, 3.6))
        axes = [ax0]
    rows = []
    ax = axes[0]
    for m, ls in zip(cb.MODALITIES, ("-", "--")):
        d = rec["fit"][m]
        hist = d["history"]
        ax.plot([h["iter"] for h in hist], [h["loss"] for h in hist], "o" + ls, ms=3.5, label=f"{m}",
                color=METHOD_COLORS[cal.method] if m == "A" else "0.3")
        rows.append({"modality": m, "steps": len(hist) - 1, "start loss": hist[0]["loss"], "final loss": d["loss"],
                     "raw sigmoid(z) loss": d["loss_raw"], "base-rate-only loss": d["loss_prior"]})
    ax.axhline(rec["fit"]["A"]["loss_prior"], color="0.6", ls=":", lw=1)
    ax.text(0, rec["fit"]["A"]["loss_prior"], " predict the base rate (A)", fontsize=7.5, va="bottom", color="0.4")
    ax.set_yscale("log")
    ax.set(xlabel="Newton step", ylabel="mean BCE on train (log)", title="loss per step")
    ax.legend()
    for ax, m in zip(axes[1:] if trajectory else [], cb.MODALITIES):
        hist = rec["fit"][m]["history"]
        e = np.asarray(rec["fit"][m]["histogram"]["edges"])
        xs = np.linspace(e[0], e[-1], 200)
        steps = sorted({0, 1, 2, 3, len(hist) - 1})
        for k, i in enumerate(s for s in steps if s < len(hist)):
            h = hist[i]
            ax.plot(xs, cb.sigmoid(h["a"] * xs + h["b"]), color=METHOD_COLORS[cal.method],
                    alpha=0.25 + 0.75 * (k + 1) / len(steps), lw=1 + (i == len(hist) - 1),
                    label=f"step {i}: a={h['a']:.2f}, b={h['b']:+.2f}")
        ax.set_yscale("logit")
        ax.set_ylim(1e-6, 0.99)
        logit_ticks(ax, "y")
        xlabel = "ẑ" if cal.method == "clip_norm" else "logit z"
        ax.set(xlabel=xlabel, ylabel="probability (logit scale)", title=f"{m}: the curve after each step")
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    plt.show()
    return pd.DataFrame(rows).round(5)


def plot_reliability(rec: dict, ev: dict | None = None, fit_name: str = "train") -> None:
    """Do the probabilities mean what they say? Predicted vs observed rate of true labels, per bin."""
    plt = _plt()
    method, name = rec["method"], rec["title"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, m in zip(axes, cb.MODALITIES):
        d = rec["fit"][m]
        series = [(f"{fit_name}, sigmoid(z)", d["reliability_raw"], "0.55", "s"),
                  (f"{fit_name}, {name}", d["reliability"], METHOD_COLORS[method], "o")]
        if ev is not None:
            series.append((f"val, {name}", ev["reliability"][m], "k", "D"))
        lo = 1.0
        for label, r, col, mk in series:
            mp, rate, cnt = map(np.asarray, (r["mean_p"], r["rate"], r["count"]))
            ok = (cnt >= 20) & (rate > 0)
            size = 12 + 60 * np.sqrt(cnt[ok] / cnt.max())
            ax.scatter(mp[ok], rate[ok], s=size, c=col, marker=mk, alpha=0.85, edgecolor="k", lw=0.4,
                       label=f"{label} (ECE {r['ece']:.4f})")
            ax.plot(mp[ok], rate[ok], color=col, lw=0.8, alpha=0.6)
            lo = min(lo, mp[ok].min() if ok.any() else lo)
        ax.plot([lo, 1], [lo, 1], color="k", lw=0.8, ls="--", label="perfect: rate = prediction")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set(xlabel="predicted probability (bin mean)", ylabel="observed rate of true labels",
               title=f"{m}: reliability (marker size ~ pairs in the bin)")
        ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    plt.show()


def plot_rank_training(rec: dict, cal: cb.Calibration) -> None:
    """Rank: nothing is fitted, but train shows what a rank is worth."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for m, col in zip(cb.MODALITIES, (METHOD_COLORS["rank"], "0.3")):
        d = rec["fit"][m]
        p = np.asarray(d["precision_at_rank"])
        r = np.arange(1, len(p) + 1)
        edges = np.unique(np.round(np.geomspace(1, len(p) + 1, 28)).astype(int))  # log-spaced rank bins
        mid = [np.sqrt(a * (b - 1)) for a, b in itertools.pairwise(edges)]
        val = [p[a - 1 : b - 1].mean() for a, b in itertools.pairwise(edges)]
        ok = np.asarray(val) > 0
        axes[0].plot(np.asarray(mid)[ok], np.asarray(val)[ok], "o-", ms=3, color=col, lw=1.6,
                     label=f"{m} ({d['labels_per_clip']:.2f} labels/clip)")
        rec_k = np.asarray(d["recall_at_k"])
        axes[1].plot(r, rec_k, color=col, lw=1.6, label=m)
    t = cal.thresholds
    if t:
        axes[1].axvline(t["top_k"], color="k", ls="--", lw=1)
        axes[1].text(t["top_k"] * 1.08, 0.04, f"top_k = {t['top_k']} (tuned on val)", fontsize=8,
                     transform=axes[1].get_xaxis_transform())
    axes[0].set(xscale="log", yscale="log", xlabel="rank within the clip", ylabel="share of clips where it is a true label",
                title="train: how often the class at rank r is really there")
    axes[1].set(xscale="log", xlabel="k", ylabel="share of all true labels in the top k",
                title="train: recall of true labels within the top k")
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    plt.show()


def plot_strength(rec: dict) -> pd.DataFrame:
    """per_class: how strongly each class is pulled toward the global curve, picked by val BCE."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    rows = []
    for ax, m in zip(axes, cb.MODALITIES):
        d = rec["fit"][m]
        c = d["strength_curve"]
        lam = [r["strength"] for r in c]
        ax.plot(lam, [r["train_loss"] for r in c], "o-", color="0.5", ms=4, label="train BCE")
        ax.plot(lam, [r["val_loss"] for r in c], "o-", color=METHOD_COLORS["per_class"], ms=4, label="val BCE")
        ax.axvline(d["strength"], color="k", ls="--", lw=1)
        ax.set(xscale="log", xlabel="shrinkage strength λ (pseudo-pairs pulling toward global)",
               ylabel="mean BCE", title=f"{m}: picked λ = {d['strength']:g}")
        ax.legend()
        rows.append({"modality": m, "picked strength": d["strength"], "train BCE": d["loss"],
                     "val BCE": min(r["val_loss"] for r in c)})
    fig.tight_layout()
    plt.show()
    return pd.DataFrame(rows)


def class_shifts(rec: dict, cal: cb.Calibration, classes: list[str]) -> pd.DataFrame:
    """per_class vs global, per class: the probability each assigns to a typical true-label logit.

    The reference logit z* is the mean logit of true labels over all train pairs. boost = p_class(z*) /
    p_global(z*): > 1 means this class's labels are believed at lower logits than the global curve thinks."""
    out = {}
    for m in cb.MODALITIES:
        d, p = rec["fit"][m], cal.params[m]
        n_pos = np.asarray(d["n_pos"], float)
        mz = np.asarray([np.nan if v is None else v for v in d["mean_z_pos"]], float)
        z_star = np.nansum(mz * n_pos) / n_pos[~np.isnan(mz)].sum()
        g = p["global"]
        pc = cb.sigmoid(np.asarray(p["a"]) * z_star + np.asarray(p["b"]))
        pg = float(cb.sigmoid(g["a"] * z_star + g["b"]))
        out[m] = pd.DataFrame({"class": classes, f"{m} train labels": n_pos.astype(int),
                               f"{m} mean logit of labels": mz, f"{m} boost": pc / pg})
    df = out["A"].merge(out["V"], on="class")
    return df


def plot_class_shifts(df: pd.DataFrame, highlight: list[str]) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for ax, m in zip(axes, cb.MODALITIES):
        x, y, n = df[f"{m} mean logit of labels"], df[f"{m} boost"], df[f"{m} train labels"]
        ax.scatter(x, y, s=8 + 3 * np.sqrt(n), c=METHOD_COLORS["per_class"], alpha=0.5, edgecolor="k", lw=0.3)
        labels = []
        for name in dict.fromkeys(highlight):
            r = df[df["class"] == name]
            if len(r) and np.isfinite(r[f"{m} mean logit of labels"].iloc[0]):
                xx, yy = r[f"{m} mean logit of labels"].iloc[0], r[f"{m} boost"].iloc[0]
                ax.scatter([xx], [yy], s=70, c="#d62728", edgecolor="k", zorder=3)
                labels.append((xx, yy, name[:26], "k"))
        ax.axhline(1, color="k", lw=0.8, ls="--")
        ax.set(yscale="log", xlabel=f"mean logit of this class's true labels ({m}, train)",
               ylabel="boost vs global curve (log)", title=f"{m}: which classes per-class Platt lifts or damps")
        _place_labels(ax, labels)
    fig.text(0.5, -0.01, "marker size ~ number of train labels; few labels → pulled toward 1 (the global curve)",
             ha="center", fontsize=8.5)
    fig.tight_layout()
    plt.show()


def plot_sweep(rec: dict, cal: cb.Calibration) -> None:
    """The threshold search on val: off-screen F1 for every (A threshold, V threshold) pair."""
    plt = _plt()
    sw = rec["val"]["sweep"]
    f1 = np.asarray(sw["f1"], float)
    ga, gv = np.asarray(sw["grid_a"]), np.asarray(sw["grid_v"])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    if cal.method == "rank":
        c = cal.thresholds["n_classes"]
        ya = [cb.rank_from_threshold(t, c) for t in ga]
        xv = [cb.rank_from_threshold(t, c) for t in gv][::-1]  # m ascending left to right
        f1 = f1[:, ::-1]
        im = ax.imshow(f1, origin="lower", aspect="auto", cmap="viridis")
        ax.set_yticks(range(len(ya)), ya)
        ax.set_xticks(range(len(xv)), xv, rotation=0)
        ax.set(ylabel="A: audible if rank ≤ k", xlabel="V: off-screen if V rank > m")
        i, j = ya.index(cal.thresholds["top_k"]), xv.index(cal.thresholds["v_rank"])
        j_sweep = len(xv) - 1 - j
    else:
        im = ax.imshow(f1, origin="lower", aspect="auto", cmap="viridis")
        ticks = np.linspace(0, len(ga) - 1, 6).round().astype(int)
        ax.set_yticks(ticks, [f"{ga[t]:.2g}" for t in ticks])
        ticks_v = np.linspace(0, len(gv) - 1, 6).round().astype(int)
        ax.set_xticks(ticks_v, [f"{gv[t]:.2g}" for t in ticks_v])
        ax.set(ylabel="A threshold: audible if A ≥ this", xlabel="V threshold: off-screen if V < this")
        i = int(np.argmin(np.abs(ga - cal.thresholds["audible_high"])))
        j = j_sweep = int(np.argmin(np.abs(gv - cal.thresholds["visible_high"])))
    ax.scatter([j], [i], marker="*", s=220, c="w", edgecolor="k", zorder=3)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="off-screen F1 (val)")
    ax.set_title(f"val: F1 of off-screen calls — best {cal.thresholds['f1']:.3f} "
                 f"(P {cal.thresholds['precision']:.2f}, R {cal.thresholds['recall']:.2f})")
    ax = axes[1]
    prec, recl = np.asarray(sw["precision"]), np.asarray(sw["recall"])
    ax.plot(recl[:, j_sweep], prec[:, j_sweep], "o-", ms=3, color=METHOD_COLORS[cal.method],
            label="move the A threshold (V fixed)")
    ax.plot(recl[i, :], prec[i, :], "s-", ms=3, color="0.4", label="move the V threshold (A fixed)")
    ax.scatter([recl[i, j_sweep]], [prec[i, j_sweep]], marker="*", s=220, c="w", edgecolor="k", zorder=3,
               label="picked")
    ax.set(xlabel="recall of off-screen pairs", ylabel="precision", title="trade-off through the picked point",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    plt.show()


# ------------------------------------------------------------------ 4. inference on the sample

def decision_table(cal: cb.Calibration, z_a, z_v, truth, classes, top: int = 8):
    """This clip under the tuned rule: the top classes by A score plus every labeled class."""
    codes = answer_key(truth, classes)
    s_a, s_v = cal.scores(z_a[None], z_v[None])
    s_a, s_v = s_a[0], s_v[0]
    dec = cal.decide(z_a[None], z_v[None])[0]
    rank_a = cb.ranks_within_clip(z_a[None])[0]
    rank_v = cb.ranks_within_clip(z_v[None])[0]
    rows = list(dict.fromkeys([*np.argsort(-s_a)[:top], *np.flatnonzero(codes != "")]))
    expect = {"A": OFF_CODE, "AV": ON_CODE, "V": ABSENT_CODE, "": ABSENT_CODE}
    df = pd.DataFrame({
        "class": [classes[i] for i in rows],
        "answer key": [TRUTH_NAMES[codes[i]] for i in rows],
        "A rank": rank_a[rows], "A score": s_a[rows], "V rank": rank_v[rows], "V score": s_v[rows],
        "decision": [DECISIONS[dec[i]] for i in rows],
        "right?": ["✓" if dec[i] == expect[codes[i]] else ("?" if dec[i] == UNCERTAIN_CODE else "✗")
                   for i in rows],
    })
    fmt = {"A score": "{:.3g}", "V score": "{:.3g}"}
    return (df.style.format(fmt).hide(axis="index")
            .apply(lambda col: [f"background-color: {DECISION_COLORS[v]}" for v in col], subset=["decision"]))


def plot_decision_plane(cal: cb.Calibration, z_a, z_v, truth, classes, annotate_top: int = 5, ax=None,
                        name: str | None = None, legend: bool = True) -> None:
    """All 309 classes of this clip in the (V, A) plane with the tuned rule's regions. With `ax`, draws into it
    (see plot_decision_planes) instead of making its own figure."""
    plt = _plt()
    codes = answer_key(truth, classes)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(8.2, 6.2))
    t = cal.thresholds
    if cal.method == "rank":
        ya = cb.ranks_within_clip(z_a[None])[0].astype(float)
        xv = cb.ranks_within_clip(z_v[None])[0].astype(float)
        c = len(classes)
        k, mm = t["top_k"] + 0.5, t["v_rank"] + 0.5
        ax.fill_between([c + 30, mm], 0.6, k, color=DECISION_COLORS["OFF-SCREEN"], alpha=0.8, lw=0)
        ax.fill_between([mm, 0.6], 0.6, k, color=DECISION_COLORS["on-screen"], alpha=0.8, lw=0)
        ax.fill_between([c + 30, 0.6], k, c + 30, color=DECISION_COLORS["absent"], alpha=0.8, lw=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(c + 30, 0.6)
        ax.set_ylim(c + 30, 0.6)
        ax.set(xlabel="V rank in this clip (log; right = most visible)",
               ylabel="A rank in this clip (log; top = most audible)")
        x, y = xv, ya
    else:
        s_a, s_v = cal.scores(z_a[None], z_v[None])
        y, x = s_a[0], s_v[0]
        lo = max(1e-7, min(x.min(), y.min()) * 0.5)
        ta, tv = t["audible_high"], t["visible_high"]
        ax.fill_between([lo, tv], ta, 0.999, color=DECISION_COLORS["OFF-SCREEN"], alpha=0.8, lw=0)
        ax.fill_between([tv, 0.999], ta, 0.999, color=DECISION_COLORS["on-screen"], alpha=0.8, lw=0)
        ax.fill_between([lo, 0.999], lo, ta, color=DECISION_COLORS["absent"], alpha=0.8, lw=0)
        ax.set_xscale("logit")
        ax.set_yscale("logit")
        ax.set_xlim(lo, 0.999)
        ax.set_ylim(lo, 0.999)
        logit_ticks(ax, sparse=not own)
        ax.set(xlabel="V score: can I see it? (logit scale)", ylabel="A score: can I hear it? (logit scale)")
    _scatter_classes(ax, x, y, codes, size=70 if own else 45)
    top = np.argsort(y if cal.method != "rank" else -y)[::-1][:annotate_top]
    for region, (xx, yy) in {"OFF-SCREEN": (0.03, 0.95), "on-screen": (0.97, 0.95), "absent": (0.5, 0.05)}.items():
        ax.text(xx, yy, region, transform=ax.transAxes, ha="left" if xx < 0.5 else "right" if xx > 0.5 else "center",
                fontsize=11 if own else 9, fontweight="bold", color="0.25", alpha=0.7)
    if legend:
        ax.legend(loc="lower right", fontsize=7.5, frameon=True)
    ax.set_title(f"{name or cal.title}: the tuned rule on this clip" if own else (name or cal.title))
    ax.grid(alpha=0.2)
    _annotate_labeled(ax, x, y, codes, classes, extra=top)
    if own:
        fig.tight_layout()
        plt.show()


def plot_decision_planes(R: dict, z_a, z_v, truth, classes, methods=None, annotate_top: int = 3) -> None:
    """plot_decision_plane for every method side by side: the same clip, five different rules."""
    plt = _plt()
    ms = list(methods or methods_in(R))
    cols = 3
    rows = -(-len(ms) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4.9 * rows), squeeze=False)
    for ax, m in zip(axes.flat, ms):
        plot_decision_plane(cb.calibration_of(R[m]), z_a, z_v, truth, classes, annotate_top, ax=ax,
                            name=title(R, m), legend=False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    for ax in axes.flat[len(ms):]:
        ax.axis("off")
    if len(ms) % cols:
        axes.flat[-1].legend(handles, labels, loc="center", fontsize=9, title="answer key", frameon=False)
    else:
        fig.legend(handles, labels, loc="lower center", ncol=4)
    fig.suptitle("the same clip under each tuned rule (shaded: where the rule says off-screen / on-screen / absent)",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    plt.show()


def sample_scores(R: dict, z_a, z_v, truth, classes, methods=None, top: int = 3):
    """This clip's scores under every method: the labeled classes and the top classes by uncalibrated A.

    Shaded when the tuned rule counts the class as audible (A column) or visible (V column). Rank cells show the
    rank in the clip instead of the score."""
    ms = list(methods or methods_in(R))
    codes = answer_key(truth, classes)
    rows = list(dict.fromkeys([*np.flatnonzero(codes != ""), *[i for i in np.argsort(-z_a)[:top] if codes[i] == ""]]))
    cells, flags = {}, {}
    for m in ms:
        cal = cb.calibration_of(R[m])
        t = cal.thresholds
        s_a, s_v = cal.scores(z_a[None], z_v[None])
        if m == "rank":
            r_a, r_v = cb.ranks_within_clip(z_a[None])[0], cb.ranks_within_clip(z_v[None])[0]
            txt_a, txt_v = [f"#{r_a[i]}" for i in rows], [f"#{r_v[i]}" for i in rows]
        else:
            txt_a, txt_v = [f"{s_a[0, i]:.3g}" for i in rows], [f"{s_v[0, i]:.3g}" for i in rows]
        cells[(title(R, m), "A")], cells[(title(R, m), "V")] = txt_a, txt_v
        flags[(title(R, m), "A")] = [s_a[0, i] >= t["audible_high"] for i in rows]
        flags[(title(R, m), "V")] = [s_v[0, i] >= t["visible_high"] for i in rows]
    df = pd.DataFrame(cells, index=pd.MultiIndex.from_arrays(
        [[classes[i][:34] for i in rows], [TRUTH_NAMES[codes[i]] for i in rows]], names=["class", "answer key"]))
    on = pd.DataFrame(flags, index=df.index)

    def shade(_):
        out = pd.DataFrame("", index=df.index, columns=df.columns)
        for col in df.columns:
            color = "#fdd0a2" if col[1] == "A" else "#c7e9c0"
            out[col] = [f"background-color: {color}" if f else "" for f in on[col]]
        return out

    return df.style.apply(shade, axis=None)


def compare_methods(R: dict, z_a, z_v, truth, classes, methods=None):
    """The same clip under every (tuned) rule: every labeled class and every class any rule calls off-screen."""
    codes = answer_key(truth, classes)
    dec = {m: cb.calibration_of(R[m]).decide(z_a[None], z_v[None])[0] for m in (methods or methods_in(R))}
    called = set()
    for d in dec.values():
        called |= set(np.flatnonzero(d == OFF_CODE))
    rows = list(dict.fromkeys([*np.flatnonzero(codes != ""), *sorted(called, key=lambda i: -z_a[i])]))
    df = pd.DataFrame({"class": [classes[i] for i in rows], "answer key": [TRUTH_NAMES[codes[i]] for i in rows]})
    for m, d in dec.items():
        df[title(R, m)] = [DECISIONS[d[i]] for i in rows]
    cols = [title(R, m) for m in dec]
    return (df.style.hide(axis="index")
            .apply(lambda col: [f"background-color: {DECISION_COLORS[v]}" for v in col], subset=cols))


# ------------------------------------------------------------------ 5. all val clips

class ValSet:
    """The val clips the cluster scored: raw logits (from val_logits.npz) and the answer key."""

    def __init__(self, R: dict, key):
        self.clips = R["val"]["clips"]
        self.z_a, self.z_v = R["val"]["z_a"], R["val"]["z_v"]
        self.targets = key.targets(self.clips)
        self.slices = key.slices(self.clips)
        self.classes = key.classes

    def evaluate(self, cal: cb.Calibration) -> dict:
        return cb.evaluate(cal, self.z_a, self.z_v, self.targets, self.slices)

    def evaluate_all(self, R: dict) -> dict:
        """calibration.evaluate for every method in R (a few seconds each)."""
        return {m: self.evaluate(cb.calibration_of(R[m])) for m in methods_in(R)}

    def logits_of(self, clip: str) -> tuple[np.ndarray, np.ndarray] | None:
        if clip not in self.clips:
            return None
        i = self.clips.index(clip)
        return self.z_a[i], self.z_v[i]


def _max_rel_diff(a: dict, b: dict) -> tuple[float, int]:
    diffs = [abs(a[k] - b[k]) / max(abs(b[k]), 1e-9) for k in b if isinstance(b[k], float) and k in a
             and a[k] is not None and np.isfinite(a[k])]
    return (max(diffs) if diffs else 0.0), len(diffs)


def check_against_cluster(ev: dict, rec: dict) -> None:
    """The val metrics recomputed here must equal the cluster's (same code, same logits)."""
    worst, n = _max_rel_diff(ev["metrics"], rec["val"]["metrics"])
    if worst < 1e-4:
        _md(f"✓ val metrics recomputed here match the cluster's ({n} numbers, max relative difference "
            f"{worst:.1e}).")
    else:
        _md(f"⚠️ val metrics recomputed here differ from the cluster's (max relative difference {worst:.2g}): "
            "the code changed since the cluster run, or the results are from another version.")


def check_all_against_cluster(evs: dict, R: dict) -> None:
    """check_against_cluster for every method, in one line."""
    worst = {m: _max_rel_diff(ev["metrics"], R[m]["val"]["metrics"]) for m, ev in evs.items()}
    bad = [title(R, m) for m, (w, _) in worst.items() if w >= 1e-4]
    n = sum(k for _, k in worst.values())
    top = max(w for w, _ in worst.values())
    if not bad:
        _md(f"✓ val metrics recomputed here match the cluster's for all {len(evs)} methods ({n} numbers, max relative "
            f"difference {top:.1e}).")
    else:
        _md(f"⚠️ val metrics recomputed here differ from the cluster's for {', '.join(bad)} (max relative difference "
            f"{top:.2g}): the code changed since the cluster run, or the results are from another version.")


def check_sample_logits(V: ValSet, clip: str, z_a, z_v, tol: float = 0.5) -> None:
    """This laptop (float16) vs the cluster (bf16 autocast) on the same clip.

    On the real val clips the audio logits differ by up to ~0.4 (mean ~0.08, correlation ~0.99) and the video
    logits by < 0.1: bf16 in the audio encoder. Larger gaps, or a different top class, point at other weights,
    prompts or preprocessing."""
    got = V.logits_of(clip)
    if got is None:
        _md(f"({clip} is not among the cluster's val clips, so there is nothing to compare with.)")
        return
    da, dv = np.abs(got[0] - z_a).max(), np.abs(got[1] - z_v).max()
    corr = min(np.corrcoef(got[0], z_a)[0, 1], np.corrcoef(got[1], z_v)[0, 1])
    top1 = got[0].argmax() == z_a.argmax() and got[1].argmax() == z_v.argmax()
    head = (f"Same clip on the cluster: max |Δz| = {da:.3f} (A), {dv:.3f} (V); correlation of the 309 logits ≥ "
            f"{corr:.3f}; top class {'the same' if top1 else 'different'} for A and V.")
    if max(da, dv) < tol and corr > 0.98 and top1:
        _md(f"✓ {head} Close classes can swap places: float16 here vs bf16 autocast on the cluster (mostly in the "
            "audio encoder).")
    else:
        _md(f"⚠️ {head} That is more than precision explains: the cluster results may come from other weights, "
            "prompts or preprocessing than this laptop's cache.")


METRIC_NAMES = {
    "map_a": "mAP A", "map_v": "mAP V", "lrap_a": "LRAP A", "lrap_v": "LRAP V", "offscreen_ap": "off-screen AP",
    "offscreen_ap_given_audible": "off-screen AP | audible", "clip_offscreen_ap": "clip off-screen AP",
    "tuned_f1": "tuned F1", "tuned_precision": "tuned P", "tuned_recall": "tuned R", "nll_a": "NLL A",
    "nll_v": "NLL V", "ece_a": "ECE A", "ece_v": "ECE V",
}
LOWER_IS_BETTER = {"nll_a", "nll_v", "ece_a", "ece_v"}


def metric_rows(R: dict, evs: dict | None = None, prefix: str = "") -> dict[str, dict]:
    """{row name: {metric name: value}} for every method in R (val)."""
    rows = {}
    for m in methods_in(R):
        src = (evs or {}).get(m, R[m]["val"])["metrics"]
        rows[label(prefix, title(R, m))] = {METRIC_NAMES[k]: src.get(k) for k in METRIC_NAMES}
    return rows


def style_metrics(rows: dict[str, dict], highlight: str | None = None):
    """Best value per column in bold; one row (`highlight`) shaded."""
    df = pd.DataFrame(rows).T.astype(float)

    def bold_best(col):
        key_ = next(k for k, v in METRIC_NAMES.items() if v == col.name)
        best = col.min() if key_ in LOWER_IS_BETTER else col.max()
        return ["font-weight: bold" if np.isclose(v, best) else "" for v in col]

    return (df.style.format("{:.3f}", na_rep="–").apply(bold_best)
            .apply(lambda r: ["background-color: #fff3cd" if r.name == highlight else "" for _ in r], axis=1))


def metrics_frame(R: dict, method: str | None = None, evs: dict | None = None):
    """All methods side by side on val (best per column in bold; `method` shaded if given)."""
    return style_metrics(metric_rows(R, evs), title(R, method) if method else None)


def plot_metric_bars(R: dict, method: str | None = None, keys=("map_a", "map_v", "lrap_a", "lrap_v", "offscreen_ap",
                                                               "offscreen_ap_given_audible", "tuned_f1")) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12.5, 3.8))
    ms = methods_in(R)
    w = 0.8 / len(ms)
    for k, m in enumerate(ms):
        vals = [R[m]["val"]["metrics"].get(key_) or 0 for key_ in keys]
        ax.bar(np.arange(len(keys)) + (k - (len(ms) - 1) / 2) * w, vals, w, color=METHOD_COLORS[m],
               edgecolor="k" if m == method else "none", lw=1.5 if m == method else 0, label=title(R, m))
    ax.set_xticks(range(len(keys)), [METRIC_NAMES[k] for k in keys])
    ax.set(ylabel="val (higher is better)", title="every method on val" + (" (outlined: this one)" if method else ""))
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    plt.show()


def plot_offscreen_pr(V: ValSet, R: dict, method: str | None = None, ax=None, prefix: str = "", ls: str = "-") -> None:
    """Off-screen detection over all (clip, class) pairs: precision-recall of the score A·(1−V). With `ax`, adds
    the curves to it (v1's notebook draws v0 and v1 in one plot)."""
    from sklearn.metrics import precision_recall_curve

    plt = _plt()
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7.5, 5))
    off = ((V.targets[..., 0] > 0.5) & (V.targets[..., 1] < 0.5)).ravel()
    for m in methods_in(R):
        cal = cb.calibration_of(R[m])
        s_a, s_v = cal.scores(V.z_a, V.z_v)
        p, r, _ = precision_recall_curve(off, (s_a * (1 - s_v)).ravel())
        mine = m == method
        lw, alpha = (2.4, 1) if mine else ((1, 0.6) if method else (1.5, 0.9))
        ax.plot(r, p, color=METHOD_COLORS[m], lw=lw, alpha=alpha, ls=ls,
                label=f"{label(prefix, title(R, m))} (AP {R[m]['val']['metrics']['offscreen_ap']:.3f})")
        t = cal.thresholds
        ax.scatter([t["recall"]], [t["precision"]], marker="*", s=160 if mine or not method else 60,
                   color=METHOD_COLORS[m], edgecolor="k", zorder=3)
    if own:
        ax.axhline(off.mean(), color="k", ls=":", lw=0.8)
        ax.text(0.99, off.mean(), f"chance {off.mean():.3f}", ha="right", va="bottom", fontsize=7.5)
        ax.set(xlabel="recall of off-screen pairs", ylabel="precision", xlim=(0, 1), ylim=(0, 1),
               title="off-screen pairs on val: score A·(1−V); ★ = tuned two-threshold rule")
        ax.legend(fontsize=7.5)
        fig.tight_layout()
        plt.show()


def plot_band(R: dict, method: str | None = None) -> pd.DataFrame:
    """The uncertain band: widen the tuned thresholds, skip clips with any class inside it."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    for m in methods_in(R):
        band = R[m]["val"]["band"]
        kept = [b["kept"] for b in band]
        mine = m == method
        kw = {"color": METHOD_COLORS[m], "lw": 2.2 if mine else (1 if method else 1.6),
              "alpha": 1 if mine or not method else 0.55, "ms": 5 if mine else 3}
        axes[0].plot(kept, [b["precision"] for b in band], "o-", label=title(R, m), **kw)
        axes[1].plot(kept, [b["recall"] for b in band], "o-", label=title(R, m), **kw)
        if mine:
            for b in band:
                axes[0].annotate(f"±{b['width']:g}", (b["kept"], b["precision"]), fontsize=7, xytext=(3, 3),
                                 textcoords="offset points")
    axes[0].set(xlabel="share of val clips kept (not skipped)", ylabel="precision of off-screen calls (kept clips)",
                title="wider band → fewer clips, cleaner calls?")
    axes[1].set(xlabel="share of val clips kept", ylabel="recall of all off-screen pairs",
                title="... at the cost of finding fewer")
    for ax in axes:
        ax.invert_xaxis()
    axes[0].legend(fontsize=7.5)
    fig.tight_layout()
    plt.show()
    if method:
        return pd.DataFrame(R[method]["val"]["band"]).rename(columns={"width": "band ± (log-odds)"}).round(3)
    parts = {title(R, m): pd.DataFrame(R[m]["val"]["band"]).set_index("width")[["kept", "precision", "recall"]]
             for m in methods_in(R)}
    out = pd.concat(parts, axis=1)
    out.index.name = "band ±"
    return out.round(3)


def class_gains(V: ValSet, R: dict, method: str, n: int = 8) -> pd.DataFrame:
    """Per class: true off-screen pairs found by this method's tuned rule vs raw's tuned rule."""
    off = (V.targets[..., 0] > 0.5) & (V.targets[..., 1] < 0.5)
    found = {}
    for m in (cb.REFERENCE, method):
        codes = cb.calibration_of(R[m]).decide(V.z_a, V.z_v)
        found[m] = ((codes == OFF_CODE) & off).sum(0)
    false = ((cb.calibration_of(R[method]).decide(V.z_a, V.z_v) == OFF_CODE) & ~off).sum(0)
    df = pd.DataFrame({"class": V.classes, "off-screen pairs": off.sum(0), "found by raw": found[cb.REFERENCE],
                       f"found by {method}": found[method], f"false calls by {method}": false})
    df["gain"] = df[f"found by {method}"] - df["found by raw"]
    df = df[df["off-screen pairs"] > 0]
    return pd.concat([df.nlargest(n, "gain"), df.nsmallest(n, "gain")]).drop_duplicates("class")


def class_gains_all(V: ValSet, R: dict, n: int = 12) -> pd.DataFrame:
    """Per class, for every method's tuned rule: true off-screen pairs found, and false off-screen calls.

    Rows: all classes together, then the n classes with the most off-screen pairs in val."""
    off = (V.targets[..., 0] > 0.5) & (V.targets[..., 1] < 0.5)
    n_off = off.sum(0)
    rows = np.argsort(-n_off, kind="stable")[:n]
    cols = {("", "off-screen pairs"): [int(n_off.sum()), *n_off[rows]]}
    for m in methods_in(R):
        called = cb.calibration_of(R[m]).decide(V.z_a, V.z_v) == OFF_CODE
        found, false = (called & off).sum(0), (called & ~off).sum(0)
        cols[(title(R, m), "found")] = [int(found.sum()), *found[rows]]
        cols[(title(R, m), "false")] = [int(false.sum()), *false[rows]]
    index = ["all classes", *[V.classes[i] for i in rows]]
    return pd.DataFrame(cols, index=pd.Index(index, name="class"))


def plot_reliability_all(evs: dict, R: dict) -> None:
    """Val reliability of every method that outputs probabilities (all but rank), A and V."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, mod in zip(axes, cb.MODALITIES):
        lo = 1.0
        for m, ev in evs.items():
            if "reliability" not in ev:
                continue
            r = ev["reliability"][mod]
            mp, rate, cnt = map(np.asarray, (r["mean_p"], r["rate"], r["count"]))
            ok = (cnt >= 20) & (rate > 0)
            ax.plot(mp[ok], rate[ok], "o-", ms=4, color=METHOD_COLORS[m], lw=1.4,
                    label=f"{title(R, m)} (ECE {r['ece']:.4f})")
            lo = min(lo, mp[ok].min() if ok.any() else lo)
        ax.plot([lo, 1], [lo, 1], color="k", lw=0.8, ls="--", label="perfect")
        ax.set(xscale="log", yscale="log", xlabel="predicted probability (bin mean)",
               ylabel="observed rate of true labels", title=f"{mod} on val: do the probabilities mean what they say?")
        ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    plt.show()


def speech_ranks(V: ValSet, R: dict, names: list[str] = SPEECH, prefix: str = "") -> pd.DataFrame:
    """Where true speech labels land in their clip's A ranking, per method (median rank, lower is better)."""
    rows = []
    for m in methods_in(R):
        s_a = cb.calibration_of(R[m]).score(V.z_a, "A")
        ranks = cb.ranks_within_clip(s_a)
        for name in names:
            c = V.classes.index(name)
            pos = V.targets[:, c, 0] > 0.5
            if pos.any():
                rows.append({"method": label(prefix, title(R, m)), "class": f"{name} ({int(pos.sum())} labels)",
                             "median A rank": float(np.median(ranks[pos, c]))})
    if not rows:
        return pd.DataFrame({"note": ["no speech labels among these val clips"]})
    df = pd.DataFrame(rows).pivot(index="class", columns="method", values="median A rank")
    cols = [label(prefix, title(R, m)) for m in methods_in(R)]
    return df[[c for c in cols if c in df.columns]]
