"""Paper figure: the proposed v3 off-screen reasoner (design, not yet trained).

    .venv/bin/python scripts/figures/v3_design.py   ->  docs/figures/v3_design.{pdf,png,svg}

v3 keeps the v1 Audio / Video decoders frozen. A new off-screen decoder asks, for each class k (query: its text
embedding), "heard but not seen?" and reads all 618 A / V answers (309 classes x {A, V}) as keys / values. No
product rule. Design notes: docs/v3_design.md.
Design notes: docs/v3_design.md. Same style as final_pipeline.py.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

plt.rcParams.update({
    "font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "font.size": 6.5,
    "pdf.fonttype": 42, "svg.fonttype": "none",
})

INK = "#222222"
MUTED = "#6b6b6b"
FROZEN_FC, FROZEN_EC = "#efefef", "#9a9a9a"
AUD_FC, AUD_EC = "#dde8f6", "#2f6db5"
VID_FC, VID_EC = "#fbe5cf", "#c96f1c"
TXT_FC, TXT_EC = "#e2f1e4", "#3e8d4f"
OFF_FC, OFF_EC = "#efe3f6", "#7d3fa0"

W, H = 160.0, 71.0           # canvas units; 20 units = 1 inch
fig = plt.figure(figsize=(W / 20, H / 20))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")
HALO = [pe.withStroke(linewidth=3.2, foreground="white")]


def box(x, y, w, h, text="", fc="white", ec=INK, lw=0.7, ls="-", r=0.8, size=6.5, color=INK, z=2, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", size=size, color=color, zorder=z + 1,
                linespacing=1.35, **kw)


def arrow(pts, color=INK, lw=0.8, ls="-", z=1, halo=False):
    pts = list(pts)
    eff = HALO if halo else None
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt",
                path_effects=eff)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=5, color=color, lw=lw,
                                 ls=ls, zorder=z, shrinkA=0, shrinkB=0, path_effects=eff))


def text(x, y, s, size=6.5, color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, size=size, color=color, ha=ha, va=va, linespacing=1.3, zorder=6, **kw)


def strip(x, y, colors, cw, ch, fade=None):
    for i, (fc, ec) in enumerate(colors):
        ax.add_patch(Rectangle((x + i * cw, y), cw, ch, fc=fc, ec=ec, lw=0.4,
                               alpha=1.0 if fade is None else fade[i], zorder=3))


def oplus(x, y, r=1.3):
    ax.add_patch(plt.Circle((x, y), r, fc="white", ec=INK, lw=0.7, zorder=4))
    ax.plot([x - r * 0.6, x + r * 0.6], [y, y], color=INK, lw=0.7, zorder=5)
    ax.plot([x, x], [y - r * 0.6, y + r * 0.6], color=INK, lw=0.7, zorder=5)


text(2.0, 67.0, r"$\bf{v3}$   an off-screen decoder that reads the audio and video answers", size=7.6, ha="left")

yV, yA, yM = 52.0, 16.0, 34.0     # rows: video, audio, middle (class names, off-screen decoder)

# ------------------------------------------------------------------------- frozen v1 decoders
fade = np.r_[np.ones(5), [0.55, 0.3]]
for y, fc, ec, xs, name, q in [(yV, VID_FC, VID_EC, "X^{V}", "Video", "can class $j$ be seen?"),
                               (yA, AUD_FC, AUD_EC, "X^{A}", "Audio", "can class $j$ be heard?")]:
    strip(2.0, y - 1.0, [(fc, ec)] * 7, 1.1, 2.0, fade=fade)
    text(5.85, y + 3.0, f"${xs}$", size=6.2)
    text(5.85, y - 3.2, "tokens", size=5.0, color=MUTED)
    arrow([(10.0, y), (14.0, y)])
    box(14.0, y - 5.0, 21.0, 10.0, f"$\\bf{{{name}\\ decoder}}$\nfrozen (v1)\n{q}", fc=FROZEN_FC, ec=ec, lw=0.9,
        size=5.8)

SX = 39.0
for y, fc, ec, lab in [(yV, VID_FC, VID_EC, "V"), (yA, AUD_FC, AUD_EC, "A")]:
    arrow([(35.0, y), (SX - 0.2, y)])
    strip(SX, y - 1.0, [(fc, ec)] * 9, 1.2, 2.0)
    text(SX + 5.4, y + 3.3, f"${lab}_1 \\ldots {lab}_{{309}}$", size=6.2, color=ec)
    text(SX + 5.4, y - 3.3, "one answer per class", size=5.0, color=MUTED)

# class names -> queries
box(2.0, yM - 5.0, 33.0, 10.0, "", fc=TXT_FC, ec=TXT_EC, lw=0.8)
text(18.5, yM + 2.4, "“male speech”, “fire crackling”, …", size=5.8, style="italic")
text(18.5, yM - 1.6, "309 class names → text embeddings", size=5.5, color=INK)

# ------------------------------------------------------------------------- off-screen decoder
RX0, RX1 = 64.0, 94.0
RC = (RX0 + RX1) / 2
box(RX0, yM - 10.0, RX1 - RX0, 20.0,
    "$\\bf{Off\\text{-}screen\\ decoder}$\ntrained\n\nfor each class $k$: heard but not seen?\nlooks at all 618 answers\n"
    "2 layers, d = 512", fc=OFF_FC, ec=OFF_EC, lw=1.0, size=5.8)
arrow([(35.0, yM), (RX0, yM)], color=TXT_EC, lw=0.9)
text(49.5, yM + 2.0, "Q: class $k$", size=6.0, weight="bold", color=TXT_EC)
arrow([(SX + 10.8, yV), (RC, yV), (RC, yM + 10.0)], color=VID_EC, lw=0.9)
arrow([(SX + 10.8, yA), (RC, yA), (RC, yM - 10.0)], color=AUD_EC, lw=0.9)
text(RC + 1.2, yM + 13.5, "K, V: the 309 V answers", size=5.6, color=VID_EC, ha="left")
text(RC + 1.2, yM - 13.5, "K, V: the 309 A answers", size=5.6, color=AUD_EC, ha="left")

# output
box(101.0, yM - 6.0, 22.0, 12.0, "$O_k$  off-screen score\n\noff-screen if $O_k \\geq t_O$", fc=OFF_FC, ec=OFF_EC,
    lw=0.9, size=6.0)
arrow([(RX1, yM), (101.0, yM)], color=OFF_EC, lw=0.9)

# ----------------------------------------------------------------------------- side notes
box(126.0, 38.0, 32.0, 16.0, "", fc="white", ec=FROZEN_EC, lw=0.6, r=1.0)
text(127.5, 51.4, "$\\bf{one\\ K, V\\ token}$ = one answer", size=5.8, ha="left")
text(127.5, 47.6, "“A of dog barking = 0.92”\n= which class (its text)\n+ A or V\n+ the value", size=5.3,
     ha="left", va="top")
box(126.0, 14.0, 32.0, 16.0, "", fc="white", ec=FROZEN_EC, lw=0.6, r=1.0)
text(127.5, 27.4, "$\\bf{what\\ v3\\ adds}$", size=5.8, ha="left")
text(127.5, 23.6, "class $k$ reads every class's\nA and V, not only its own:\n“male speech” can look at\n"
     "V of “man speaking”", size=5.3, ha="left", va="top")

# ---------------------------------------------------------------------------------------- legend
LY = 3.6
box(2.0, LY - 1.3, 3.6, 2.6, "", fc=FROZEN_FC, ec=FROZEN_EC, lw=0.6)
text(6.6, LY, "frozen", size=5.6, ha="left")
box(16.0, LY - 1.3, 3.6, 2.6, "", fc=OFF_FC, ec=OFF_EC, lw=0.8)
text(20.6, LY, "trained: BCE on off-screen labels (heard and not seen)", size=5.6, ha="left")

out = Path(__file__).resolve().parents[2] / "docs" / "figures" / "v3_design"
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".svg"))
fig.savefig(out.with_suffix(".png"), dpi=300)
print(out.with_suffix(".png"))
