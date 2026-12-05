"""Vertical overview of v3, in the style of docs/figures/stage1_overview.png.

    .venv/bin/python scripts/figures/v3_overview.py   ->  docs/figures/v3_overview.{pdf,png,svg}

v3: the v1 Audio / Video decoders (frozen) answer each class; a trained off-screen decoder takes the class text as
query and all 618 answers as keys / values, and outputs the off-screen score O directly (no product rule).
Design: docs/v3_design.md. The goat / laughter numbers are an illustration, like in stage1_overview.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "none"})

# canvas in pixels of the reference figure (y grows downward); 100 px = 1 inch
W, H = 1024, 1580
fig = plt.figure(figsize=(W / 100, H / 100))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")

INK, SUB, LINE = "#222222", "#555555", "#5f5f5f"
STYLE = {                       # face, edge
    "data": ("#f2f0ea", "#8e8a82"),
    "frozen": ("#ececfb", "#5b55b0"),
    "trained": ("#e4f3ec", "#2f7d5a"),
    "loss": ("#fbebe7", "#d4603a"),
}
LOSS = "#d4603a"
TITLE, BODY = 11.5, 9.6         # pt


def box(x0, y0, x1, y1, title, lines=(), kind="data"):
    fc, ec = STYLE[kind]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=7", fc=fc, ec=ec,
                                lw=1.1, zorder=2))
    n = 1 + len(lines)
    step = 27
    top = (y0 + y1) / 2 - (n - 1) * step / 2
    ax.text((x0 + x1) / 2, top, title, ha="center", va="center", size=TITLE, weight="bold", color=INK, zorder=3)
    for i, s in enumerate(lines):
        ax.text((x0 + x1) / 2, top + (i + 1) * step, s, ha="center", va="center", size=BODY, color=SUB, zorder=3)


def arrow(pts, color=LINE, ls="-"):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=1.2, ls=ls, zorder=1, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="->", mutation_scale=13, color=color, lw=1.2, ls=ls,
                                 zorder=1, shrinkA=0, shrinkB=2))


def label(x, y, s, ha="left", color=SUB):
    ax.text(x, y, s, ha=ha, va="center", size=BODY, color=color, zorder=4,
            bbox=dict(fc="white", ec="none", pad=1.5))


C1, C2, C3 = (68, 322), (383, 637), (698, 952)          # three columns
mid = lambda c: (c[0] + c[1]) / 2                         # noqa: E731

# 1. inputs ---------------------------------------------------------------------------------------------
box(C1[0], 60, C1[1], 168, "Video", ["10 s goat clip", "300 frames, 30 fps"])
box(C2[0], 60, C2[1], 168, "Audio", ["Bleat + laughter", "10 s waveform"])
box(C3[0], 60, C3[1], 168, "Class names", ["'goat bleating', ...", "309 strings, fixed"])
for c in (C1, C2, C3):
    arrow([(mid(c), 168), (mid(c), 240)])

# 2. encoders (PE-AV, frozen) ---------------------------------------------------------------------------
box(C1[0], 240, C1[1], 348, "Video encoder", ["PE-L + Transformer", "Frozen"], "frozen")
box(C2[0], 240, C2[1], 348, "Audio encoder", ["DAC-VAE + Transformer", "Frozen"], "frozen")
box(C3[0], 240, C3[1], 348, "Text encoder", ["ModernBERT Transformer", "Frozen, run once"], "frozen")

# 3. v1 decoders (frozen in v3) -------------------------------------------------------------------------
DY0, DY1 = 450, 558
box(C1[0], DY0, C1[1], DY1, "Video decoder", ["Decoder + visible head", "Frozen, from v1"], "frozen")
box(C2[0], DY0, C2[1], DY1, "Audio decoder", ["Decoder + audible head", "Frozen, from v1"], "frozen")
arrow([(130, 348), (130, DY0)])
label(140, 395, "300 × 1792")
arrow([(445, 348), (445, DY0)])
label(455, 395, "250 × 1792")
# class text: one bus to both decoders (their queries) and down the right side to the off-screen decoder
BUS = 405
QX = 870
ax.plot([QX, QX], [348, BUS], color=LINE, lw=1.2, zorder=1)
ax.plot([270, QX], [BUS, BUS], color=LINE, lw=1.2, zorder=1)
arrow([(270, BUS), (270, DY0)])
arrow([(585, BUS), (585, DY0)])
label(880, 375, "309 × 1024")

# 4. answers --------------------------------------------------------------------------------------------
AY0, AY1 = 630, 738
box(C1[0], AY0, C1[1], AY1, "V answers, 309", ["goat .95", "laughing .04"])
box(C2[0], AY0, C2[1], AY1, "A answers, 309", ["goat .97", "laughing .91"])
arrow([(mid(C1), DY1), (mid(C1), AY0)])
arrow([(mid(C2), DY1), (mid(C2), AY0)])

# 5. off-screen decoder (trained) -----------------------------------------------------------------------
OX0, OX1, OY0, OY1 = 200, 637, 820, 928
box(OX0, OY0, OX1, OY1, "Off-screen decoder", ["Query: class text + its own A, V", "Key, value: all 618 answers", "Trained"],
    "trained")
arrow([(mid(C1), AY1), (mid(C1), OY0)])
arrow([(mid(C2), AY1), (mid(C2), OY0)])
label(mid(C1) + 10, 779, "309 tokens")
label(mid(C2) + 10, 779, "309 tokens")
arrow([(QX, BUS), (QX, 874), (OX1, 874)])
label(QX + 10, 790, "query")

# 6. head -----------------------------------------------------------------------------------------------
HY0, HY1 = 1000, 1080
box(OX0 + 60, HY0, OX1 - 60, HY1, "Off-screen head", ["Linear + sigmoid"], "trained")
arrow([(mid((OX0, OX1)), OY1), (mid((OX0, OX1)), HY0)])

# 7. prediction, answer key, loss -----------------------------------------------------------------------
PY0, PY1 = 1150, 1258
PX0, PX1 = 232, 592
box(PX0, PY0, PX1, PY1, "Predictions, 309 × 1", ["goat: O .02", "laughing: O .89"])
arrow([(mid((OX0, OX1)), HY1), (mid((OX0, OX1)), PY0)])
box(C3[0], 990, C3[1], 1098, "Answer key", ["off = audible and not visible", "goat 0,  laughing 1"])
box(C3[0], 1165, C3[1], 1245, "BCE loss", ["Per class"], "loss")
arrow([(mid(C3), 1098), (mid(C3), 1165)], color=LOSS)
arrow([(PX1, 1215), (C3[0], 1215)], color=LOSS)

# 8. decision, stage 2 ----------------------------------------------------------------------------------
box(150, 1330, 675, 1414, "Decision rule", ["Off-screen if O ≥ $t_O$  (one threshold, tuned on val)"])
arrow([(mid((PX0, PX1)), PY1), (mid((PX0, PX1)), 1330)], ls=(0, (4, 3)))
box(PX0, 1484, PX1, 1568, "Off-screen labels", ["'people laughing', to stage 2"])
arrow([(mid((PX0, PX1)), 1414), (mid((PX0, PX1)), 1484)], ls=(0, (4, 3)))

# legend ------------------------------------------------------------------------------------------------
fig.set_size_inches(W / 100, (H + 70) / 100)
ax.set_ylim(H + 70, 0)
LY = H + 35
arrow([(75, LY), (135, LY)])
ax.text(147, LY, "Forward, both modes", va="center", size=BODY + 0.4, color=INK)
arrow([(375, LY), (435, LY)], ls=(0, (4, 3)))
ax.text(447, LY, "Inference only", va="center", size=BODY + 0.4, color=INK)
arrow([(630, LY), (690, LY)], color=LOSS)
ax.text(702, LY, "Loss, training only", va="center", size=BODY + 0.4, color=INK)

out = Path(__file__).resolve().parents[2] / "docs" / "figures" / "v3_overview"
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".svg"))
fig.savefig(out.with_suffix(".png"), dpi=150)
print(out.with_suffix(".png"))
