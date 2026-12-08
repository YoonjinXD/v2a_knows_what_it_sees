"""Figures and tables shared by the team notebooks: 02_v0_zero_shot, 03_v1_av_decoders, inference_walkthrough.

Nothing is trained here. A run's val results are its saved val logits (evaluation/results/<run>/val_logits.npz);
`Run` re-tunes the two global thresholds from them with the cluster's code (eval/metrics.py) and checks the result
against the eval.json the cluster wrote. PE-AV (and v1's decoders) run on one clip on this machine.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from v2a_offscreen.eval.metrics import evaluate, offscreen_score, sigmoid, threshold_curve, truths
from v2a_offscreen.eval.report import (
    METRIC_NAMES,
    SLICE_NAMES,
    SLICES,
    load_logits,
    load_off_logits,
)
from v2a_offscreen.inference.decision import ABSENT_CODE, OFF_CODE, ON_CODE, decide
from v2a_offscreen.viz import explore as ex

TRUTH_COLORS = {"A": "#d62728", "AV": "#2ca02c", "V": "#1f77b4"}
TRUTH_NAMES = {"A": "off-screen (A only)", "AV": "on-screen (AV)", "V": "silent source (V only)", "": "not in clip"}
DECISIONS = {ON_CODE: "on-screen", OFF_CODE: "OFF-SCREEN", ABSENT_CODE: "absent"}
DECISION_COLORS = {"on-screen": "#c7e9c0", "OFF-SCREEN": "#fcbba1", "absent": "#f0f0f0"}
HEAD_COLORS = {"A": "#d95f02", "V": "#1b9e77", "off": "#d62728"}
SPEECH = ["male speech, man speaking", "female speech, woman speaking", "child speech, kid speaking"]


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
    """Separate video and audio players plus the answer key for one clip."""
    from IPython.display import Audio, Video

    d = ex.clip_dir(cfg, clip)
    truth = ex.labels_of(key, clip)
    flags = [k.replace("_", " ") for k, v in ex.flags_of(key, clip).items() if v]
    _md(f"**{clip}** · original VGGSound label: *{key.original.get(clip, '?')}* · clip flags: "
        f"{', '.join(flags) or 'none'}")

    _display(Video(str(d / "video.mp4"), embed=True, width=480))
    _display(Audio(filename=str(d / "audio.wav")))
    _display(style_truth(truth))
    return truth


def style_truth(truth: pd.DataFrame):
    t = truth[["class", "modality"]].copy()
    t["meaning"] = t["modality"].map(TRUTH_NAMES)
    return t.style.apply(lambda col: [f"background-color: {TRUTH_COLORS[m]}33" for m in t["modality"]],
                         subset=["modality", "meaning"]).hide(axis="index")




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
                xlabel: str = "logit z = emb · text · scale + bias", thresholds: tuple[float, float] | None = None
                ) -> None:
    """The 309 numbers a version outputs: the top classes by logit, plus every labeled class, for A and V. With
    `thresholds` (t_a, t_v), a dashed line marks each head's threshold."""
    plt = _plt()
    codes = answer_key(truth, classes)
    labeled = [i for i, c in enumerate(codes) if c]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.27 * (top + len(labeled)) + 1.6))
    cuts = thresholds or (None, None)
    for ax, z, title, cut in [(axes[0], z_a, titles[0], cuts[0]), (axes[1], z_v, titles[1], cuts[1])]:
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
            ax.text(z[i] + 0.05, yy, f"σ(z) = {sigmoid(z[i]):.1e}", va="center", fontsize=7.5, color="0.3")
        ax.set_yticks(y, [f"{rank[i]:>3}. {classes[i][:34]}" for i in rows], fontsize=8)
        ax.invert_yaxis()
        if extra:
            ax.axhline(len(shown) - 0.2, color="0.5", lw=0.8, ls=":")
        ax.set_xlim(base, max(z.max(), cut if cut is not None else -np.inf) + 1.6)
        if cut is not None:
            ax.axvline(cut, color="k", ls="--", lw=1)
            ax.text(cut, -0.9, f" threshold {cut:.2f}", fontsize=7.5, va="bottom")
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


# ------------------------------------------------------------------ a run's val results

class Run:
    """One run's val logits, answer key, re-tuned thresholds and metrics (v0 or a v1 training run)."""

    def __init__(self, d: str | Path, key, name: str | None = None):
        self.dir = Path(d)
        if not (self.dir / "val_logits.npz").exists():
            raise FileNotFoundError(f"no val_logits.npz in {self.dir}: run its cluster step (05 for v0, 06 for v1), "
                                    "push "
                                    "results/ there and git pull here")
        self.name = name or self.dir.name
        self.clips, self.z_a, self.z_v = load_logits(self.dir / "val_logits.npz")
        self.z_off = load_off_logits(self.dir / "val_logits.npz")  # round-4 runs with the learned off-screen head
        self.targets, self.slices, self.classes = key.targets(self.clips), key.slices(self.clips), key.classes
        self.metrics = evaluate(self.z_a, self.z_v, self.targets, self.slices, z_off=self.z_off)
        self.t_a, self.t_v, self.t_o = self.metrics["t_a"], self.metrics["t_v"], self.metrics["t_o"]
        self.thr = {"t_a": self.t_a, "t_v": self.t_v, "t_o": self.t_o}  # what decision_table & co. take
        saved = self.dir / "eval.json"
        self.saved = json.loads(saved.read_text()) if saved.exists() else {}
        self.per_class = pd.read_csv(self.dir / "per_class.csv").set_index("class")

    @property
    def o(self) -> np.ndarray:
        """The off-screen score this run's t_O cuts: σ(z_A)·(1−σ(z_V)), or σ(z_off) with the learned head."""
        return offscreen_score(self.z_a, self.z_v, z_off=self.z_off)

    def logits_of(self, clip: str) -> tuple[np.ndarray, np.ndarray] | None:
        if clip not in self.clips:
            return None
        i = self.clips.index(clip)
        return self.z_a[i], self.z_v[i]

    def header(self) -> None:
        m = self.metrics
        score = "σ(z_A)·(1−σ(z_V))" if self.z_off is None else "σ(z_off)"
        _md(f"**{self.name}** · `{self.dir}` · {m['clips']:,} val clips · off-screen if **O = {score} ≥ "
            f"{self.t_o:.3g}** (one threshold for all classes, tuned on val) · diagnostic head thresholds: A ≥ "
            f"{self.t_a:.2f} (p ≥ {sigmoid(self.t_a):.3g}), V ≥ {self.t_v:.2f} (p ≥ {sigmoid(self.t_v):.3g})")

    def check(self) -> None:
        """The metrics recomputed here must equal the cluster's eval.json (same code, same logits)."""
        diffs = [abs(self.metrics[k] - v) / max(abs(v), 1e-9) for k, v in self.saved.items()
                 if isinstance(v, float) and k in self.metrics and np.isfinite(v)]
        worst = max(diffs) if diffs else 0.0
        if not diffs:
            _md(f"(no eval.json in `{self.dir}` to compare with)")
        elif worst < 1e-6:
            _md(f"✓ {self.name}: val metrics recomputed here match `eval.json` ({len(diffs)} numbers).")
        else:
            _md(f"⚠️ {self.name}: val metrics recomputed here differ from `eval.json` (max relative difference "
                f"{worst:.2g}). Re-run `python evaluation/evaluate.py` after changing eval/metrics.py.")


def check_sample_logits(run: Run, clip: str, z_a, z_v, tol: float = 0.5) -> None:
    """This laptop (float16) vs the cluster (bf16 autocast) on the same clip.

    On the real val clips the audio logits differ by up to ~0.4 (mean ~0.08, correlation ~0.99) and the video
    logits by < 0.1: bf16 in the audio encoder. Larger gaps, or a different top class, point at other weights,
    prompts or preprocessing."""
    got = run.logits_of(clip)
    if got is None:
        _md(f"({clip} is not among the cluster's val clips, so there is nothing to compare with.)")
        return
    da, dv = np.abs(got[0] - z_a).max(), np.abs(got[1] - z_v).max()
    corr = min(np.corrcoef(got[0], z_a)[0, 1], np.corrcoef(got[1], z_v)[0, 1])
    top1 = got[0].argmax() == z_a.argmax() and got[1].argmax() == z_v.argmax()
    head = (f"Same clip on the cluster: max |Δz| = {da:.3f} (A), {dv:.3f} (V); correlation of the 309 logits ≥ "
            f"{corr:.3f}; top class {'the same' if top1 else 'different'} for A and V.")
    if max(da, dv) < tol and corr > 0.98 and top1:
        _md(f"✓ {head} Close classes can swap places: float16 here vs bf16 autocast on the cluster.")
    else:
        _md(f"⚠️ {head} That is more than precision explains: the cluster results may come from other weights, "
            "prompts or preprocessing than this laptop's cache.")


# ------------------------------------------------------------------ the threshold

def plot_threshold_search(run: Run) -> None:
    """How the global thresholds are picked. Top: the decision threshold t_O on the off-screen score
    O = σ(z_A)·(1−σ(z_V)). Below: the diagnostic head thresholds t_A, t_V. Left: the scores of true and false pairs;
    right: precision / recall / F1 of `score >= t` for every possible t. Each picked t has the best F1."""
    plt = _plt()
    y = truths(run.targets)
    o = run.o
    rows = [("off-screen", "off", o, run.t_o, y["off"], True, "the off-screen score O = σ(z_A)·(1−σ(z_V))"
             if run.z_off is None else "the off-screen score O = σ(z_off) (learned head)",
             "off-screen if O ≥ t: THE decision"),
            ("A", "A", run.z_a, run.t_a, y["a"], False, "the A logit", "audible if z ≥ t: diagnostic"),
            ("V", "V", run.z_v, run.t_v, y["v"], False, "the V logit", "visible if z ≥ t: diagnostic")]
    fig, axes = plt.subplots(3, 2, figsize=(13, 10.6), gridspec_kw={"width_ratios": [1, 1.25]})
    for row, (h, c_key, z, t, pos, log, what, rule) in enumerate(rows):
        color = HEAD_COLORS.get(c_key, DECISION_COLORS["OFF-SCREEN"])
        ax = axes[row, 0]
        if log:
            lo = max(np.quantile(z, 0.001), 1e-12)
            bins = np.logspace(np.log10(lo), np.log10(z.max() * 1.05), 70)
        else:
            bins = np.linspace(np.quantile(z, 0.001), z.max() + 0.1, 70)
        ax.hist(z[~pos], bins=bins, histtype="step", lw=1.5, color="0.45",
                label=f"not a label ({(~pos).sum():,} pairs)")
        ax.hist(z[pos], bins=bins, histtype="step", lw=1.8, color=color, label=f"true label ({pos.sum():,})")
        ax.axvline(t, color="k", ls="--", lw=1)
        ax.set(yscale="log", xlabel=what, ylabel="(clip, class) pairs (log)",
               title=f"{h}: val scores of true and false pairs")
        if log:
            ax.set_xscale("log")
        ax.text(t, ax.get_ylim()[0] * 1.5, f" t = {t:.3g}", fontsize=8, va="bottom")
        ax.legend(loc="upper right" if not log else "upper left", fontsize=7.5)
        ax = axes[row, 1]
        c = threshold_curve(z, pos)
        keep = (c["recall"] > 0.005) & (c["recall"] < 0.995)
        step = max(1, int(keep.sum() // 3000))
        tt = c["threshold"][keep][::step]
        for k, col in (("precision", "#1f77b4"), ("recall", "#ff7f0e"), ("f1", "k")):
            ax.plot(tt, c[k][keep][::step], color=col, lw=1.6 if k == "f1" else 1.1, label=k)
        i = int(np.argmax(c["f1"]))
        ax.axvline(t, color="k", ls="--", lw=1)
        ax.scatter([t], [c["f1"][i]], s=50, c="k", zorder=3)
        note = f"at t = {t:.3g}" if log else f"at t = {t:.2f} (p = {sigmoid(t):.3g})"
        ax.annotate(f"best F1 {c['f1'][i]:.3f}\n{note}", (t, c["f1"][i]), xytext=(8, 10), textcoords="offset points",
                    fontsize=8)
        ax.set(xlabel=f"threshold t on {what} ({rule})", ylim=(0, 1.02),
               title=f"{h}: every possible threshold, one for all 309 classes")
        if log:
            ax.set_xscale("log")
        ax.legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    plt.show()


# ------------------------------------------------------------------ one clip

def decision_table(z_a, z_v, thr: dict, truth, classes, top: int = 8):
    """This clip under a run's thresholds (`Run.thr`): the top classes by O plus every labeled class. Off-screen if
    O ≥ t_O; otherwise on-screen if z_A ≥ t_A, else absent. ✓ = agrees with the key."""
    codes = answer_key(truth, classes)
    o = offscreen_score(z_a, z_v)
    dec = decide(z_a, z_v, thr["t_o"], thr["t_a"])
    rank_a = np.argsort(np.argsort(-z_a, kind="stable"), kind="stable") + 1
    rank_v = np.argsort(np.argsort(-z_v, kind="stable"), kind="stable") + 1
    rows = list(dict.fromkeys([*np.argsort(-o)[:top], *np.flatnonzero(codes != "")]))
    expect = {"A": OFF_CODE, "AV": ON_CODE, "V": ABSENT_CODE, "": ABSENT_CODE}
    df = pd.DataFrame({
        "class": [classes[i] for i in rows],
        "answer key": [TRUTH_NAMES[codes[i]] for i in rows],
        "A logit": z_a[rows], "A rank": rank_a[rows],
        "V logit": z_v[rows], "V rank": rank_v[rows],
        "O": o[rows], "O ≥ t_O?": ["yes" if o[i] >= thr["t_o"] else "" for i in rows],
        "decision": [DECISIONS[dec[i]] for i in rows],
        "right?": ["✓" if dec[i] == expect[codes[i]] else "✗" for i in rows],
    })
    return (df.style.format({"A logit": "{:.2f}", "V logit": "{:.2f}", "O": "{:.3g}"}).hide(axis="index")
            .apply(lambda col: [f"background-color: {DECISION_COLORS[v]}" for v in col], subset=["decision"]))


def plot_decision_plane(z_a, z_v, thr: dict, truth, classes, name: str = "", annotate_top: int = 5,
                        ax=None, legend: bool = True) -> None:
    """All 309 classes of this clip in the (V logit, A logit) plane with the regions the rule makes: off-screen
    where O ≥ t_O (bounded by a curve), else on-screen above t_A and absent below."""
    plt = _plt()
    from matplotlib.colors import ListedColormap

    codes = answer_key(truth, classes)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(8.2, 6.2))
    t_a, t_o = thr["t_a"], thr["t_o"]
    pad = 1.0
    x0, x1 = z_v.min() - pad, z_v.max() + pad
    y0, y1 = min(z_a.min(), t_a) - pad, max(z_a.max(), t_a) + pad
    gx, gy = np.meshgrid(np.linspace(x0, x1, 400), np.linspace(y0, y1, 400))
    region = decide(gy, gx, t_o, t_a)
    cmap = ListedColormap([DECISION_COLORS["on-screen"], DECISION_COLORS["OFF-SCREEN"], DECISION_COLORS["absent"]])
    ax.pcolormesh(gx, gy, region, cmap=cmap, vmin=-0.5, vmax=2.5, alpha=0.8, shading="auto", rasterized=True)
    ax.contour(gx, gy, offscreen_score(gy, gx), levels=[t_o], colors="k", linewidths=0.8, linestyles="--")
    ax.set(xlim=(x0, x1), ylim=(y0, y1), xlabel="V logit: can I see it?",
           ylabel=f"A logit: can I hear it?  (on-screen vs absent at t_A = {t_a:.2f})")
    _scatter_classes(ax, z_v, z_a, codes, size=70 if own else 45)
    for code, label in ((OFF_CODE, "OFF-SCREEN"), (ON_CODE, "on-screen"), (ABSENT_CODE, "absent")):
        inside = region == code
        if inside.mean() > 0.03:  # label each region at its middle, if it is big enough to hold the word
            ax.text(np.median(gx[inside]), np.median(gy[inside]), label, ha="center", va="center",
                    fontsize=11 if own else 9, fontweight="bold", color="0.25", alpha=0.7)
    if legend:
        ax.legend(loc="lower right", fontsize=7.5, frameon=True)
    ax.set_title(f"{name}: O ≥ {t_o:.3g} on this clip (dashed curve)" if own else name)
    ax.grid(alpha=0.2)
    _annotate_labeled(ax, z_v, z_a, codes, classes, extra=np.argsort(-offscreen_score(z_a, z_v))[:annotate_top])
    if own:
        fig.tight_layout()
        plt.show()


def compare_decisions(versions: dict[str, tuple], truth, classes):
    """The same clip under several versions: {name: (z_a, z_v, thr)}. Rows: every labeled class and every class
    some version calls off-screen."""
    codes = answer_key(truth, classes)
    dec = {n: decide(za, zv, thr["t_o"], thr["t_a"]) for n, (za, zv, thr) in versions.items()}
    called = set()
    for d in dec.values():
        called |= set(np.flatnonzero(d == OFF_CODE))
    rows = list(dict.fromkeys([*np.flatnonzero(codes != ""), *sorted(called)]))
    df = pd.DataFrame({"class": [classes[i] for i in rows], "answer key": [TRUTH_NAMES[codes[i]] for i in rows]})
    for n, d in dec.items():
        df[n] = [DECISIONS[d[i]] for i in rows]
    return (df.style.hide(axis="index")
            .apply(lambda col: [f"background-color: {DECISION_COLORS[v]}" for v in col], subset=list(dec)))


# ------------------------------------------------------------------ all val clips

def metrics_frame(runs: dict[str, dict], keys: list[str] | None = None, names: dict | None = None):
    """One row per run/version, one column per metric (eval/report.py's names); the best value per column bold."""
    keys = keys or ["map_a", "map_v", "map_off", "f1_a", "f1_v", "f1_off", "precision_off", "recall_off",
                    "acc_off"]
    names = names or {**METRIC_NAMES, **SLICE_NAMES}
    df = pd.DataFrame({n: {names.get(k, k): m.get(k) for k in keys} for n, m in runs.items()}).T.astype(float)
    return df.style.format("{:.3f}", na_rep="–").highlight_max(axis=0, props="font-weight: bold")


def predict_nothing(run: Run) -> dict:
    """The reference that calls nothing audible, visible or off-screen."""
    from v2a_offscreen.eval.metrics import stage1_metrics

    zeros = np.zeros(run.z_a.shape)
    return stage1_metrics(zeros, zeros, run.targets, np.inf, np.inf, np.inf, run.slices)


def plot_metric_bars(runs: dict[str, dict], keys=("map_a", "map_v", "map_off", "f1_a", "f1_v", "f1_off")) -> None:
    plt = _plt()
    names = list(runs)
    fig, ax = plt.subplots(figsize=(12.5, 3.8))
    w = 0.8 / len(names)
    colors = ["#7f7f7f", "#d95f02", "#7570b3", "#1b9e77", "#e7298a"]
    for j, n in enumerate(names):
        vals = [runs[n].get(k, np.nan) for k in keys]
        x = np.arange(len(keys)) + (j - (len(names) - 1) / 2) * w
        ax.bar(x, vals, width=w, color=colors[j % len(colors)], label=n)
        for xx, v in zip(x, vals):
            ax.text(xx, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(np.arange(len(keys)), [METRIC_NAMES.get(k, k) for k in keys])
    ax.set(ylim=(0, 1), ylabel="val", title="val metrics (mAP: no threshold; F1 off: at t_O; F1 A / V: at t_A / t_V)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def offscreen_errors(runs: dict[str, Run]) -> pd.DataFrame:
    """Where off-screen calls (O ≥ t_O) go wrong, in pairs. A false call is a pair called off-screen whose answer
    key is on-screen (AV: V missed it), silent (V only: A heard something that is not there) or absent (A false
    alarm). A miss is a true off-screen pair with O < t_O: either A is below its diagnostic threshold t_A (A
    missed it), or A is above it and V is too high (V called it visible)."""
    rows = {}
    for n, r in runs.items():
        y = truths(r.targets)
        a = r.z_a >= r.t_a
        called = r.o >= r.t_o
        rows[n] = {
            "true off-screen pairs": int(y["off"].sum()),
            "called off-screen": int(called.sum()),
            "✓ correct": int((called & y["off"]).sum()),
            "✗ was on-screen (AV)": int((called & y["a"] & y["v"]).sum()),
            "✗ was silent (V only)": int((called & ~y["a"] & y["v"]).sum()),
            "✗ not in clip": int((called & ~y["a"] & ~y["v"]).sum()),
            "missed: A below t_A": int((y["off"] & ~called & ~a).sum()),
            "missed: A ok, V too high": int((y["off"] & ~called & a).sum()),
        }
    return pd.DataFrame(rows).T


def slices_table(runs: dict[str, dict]):
    """Off-screen F1 on the clip slices (voice-over and background music are the typical off-screen sounds;
    static-image clips have little to see)."""
    return metrics_frame(runs, [f"f1_off[{k}]" for k in SLICES])


def speech_ranks(runs: dict[str, Run], names: list[str] = SPEECH) -> pd.DataFrame:
    """Where true speech labels land in their clip's A ranking (median rank of 309, lower is better), and how
    many of them clear the A threshold."""
    rows = []
    for n, r in runs.items():
        ranks = np.argsort(np.argsort(-r.z_a, axis=1, kind="stable"), axis=1, kind="stable") + 1
        for name in names:
            c = r.classes.index(name)
            pos = r.targets[:, c, 0] > 0.5
            if pos.any():
                rows.append({"version": n, "class": f"{name} ({int(pos.sum())} labels)",
                             "median A rank": float(np.median(ranks[pos, c])),
                             "share ≥ t_A": float((r.z_a[pos, c] >= r.t_a).mean())})
    if not rows:
        return pd.DataFrame({"note": ["no speech labels among these val clips"]})
    return pd.DataFrame(rows).pivot(index="class", columns="version").round(2)


def plot_per_class_ap(r0: Run, r1: Run, highlight: list[str]) -> pd.DataFrame:
    """Per-class AP on val, one version against another: which classes did training help, which not?"""
    plt = _plt()
    a, b = r0.per_class, r1.per_class
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0))
    out = {}
    for ax, col, h, n_col in [(axes[0], "ap_a", "A", "n_audible"), (axes[1], "ap_v", "V", "n_visible"),
                              (axes[2], "ap_off", "off", "n_offscreen")]:
        x, y, n = a[col], b[col], b[n_col]
        ok = x.notna() & y.notna()
        ax.scatter(x[ok], y[ok], s=6 + 4 * np.sqrt(n[ok]), c=HEAD_COLORS[h], alpha=0.45, edgecolor="k", lw=0.3)
        ax.plot([0, 1], [0, 1], color="k", lw=0.8, ls="--")
        items = [(x[c], y[c], c[:26], "#d62728") for c in dict.fromkeys(highlight) if c in x.index and ok[c]]
        for xx, yy, _, _ in items:
            ax.scatter([xx], [yy], s=60, c="#d62728", edgecolor="k", zorder=3)
        ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel=f"{r0.name} AP", ylabel=f"{r1.name} AP",
               title=f"{h}: {int((y[ok] > x[ok]).sum())} of {int(ok.sum())} classes above the diagonal")
        _place_labels(ax, items)
        out[h] = (y - x)[ok]
    fig.text(0.5, -0.01, f"per-class AP on val; marker size ~ val clips with the label; above the diagonal = "
             f"{r1.name} better", ha="center", fontsize=8.5)
    fig.tight_layout()
    plt.show()
    gain = pd.DataFrame({"A gain": out["A"], "V gain": out["V"], "off gain": out["off"]})
    return pd.concat([gain.nlargest(5, "off gain"), gain.nsmallest(5, "off gain")]).round(3)


def all_runs(key, root: str | Path = "evaluation/results") -> dict[str, Run]:
    """Every run with saved val logits (v0 and every v1 training run)."""
    return {str(p.parent.relative_to(root)): Run(p.parent, key) for p in sorted(Path(root).glob("**/val_logits.npz"))}
