"""Talk figure for the opening: the whole idea in two rows, simplified.

    .venv/bin/python scripts/figures/overview_pipeline.py   ->  docs/figures/overview_pipeline.{pdf,png,svg}

Top: Stage 1 (find), a simplified v3_pipeline.py (no token strips, sizes or parameter counts).
Bottom: Stage 2 (remove), reduced to SAM Audio with two inputs: the clip's audio and the off-screen class name.
Same colours and fonts as v3_pipeline.py.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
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
TXT_EC = "#3e8d4f"
OFF_FC, OFF_EC = "#efe3f6", "#7d3fa0"
S2_FC, S2_EC = "#ecebf8", "#5b55a8"

W, H = 156.0, 92.0
Y0 = 10.0               # canvas units; 20 units = 1 inch
fig = plt.figure(figsize=(W / 20, (H - Y0) / 20))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(Y0, H)
ax.set_aspect("equal")
ax.axis("off")
FS = 1.3                # font scale for the talk


def box(x, y, w, h, text="", fc="white", ec=INK, lw=0.7, ls="-", r=0.8, size=6.5, color=INK, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", size=size * FS, color=color, zorder=z + 1,
                linespacing=1.35)


def arrow(pts, color=INK, lw=0.8, ls="-", z=1):
    pts = list(pts)
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=5.5, color=color, lw=lw,
                                 ls=ls, zorder=z, shrinkA=0, shrinkB=0))


def text(x, y, s, size=6.5, color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, size=size * FS, color=color, ha=ha, va=va, linespacing=1.35, zorder=6, **kw)


def bold(s):
    return "$\\bf{" + s.replace(" ", "\\ ").replace("-", "\\text{-}") + "}$"


def frozen(x1, y1):
    """Snowflake at the top-right corner (x1, y1) of a frozen box."""
    ax.text(x1 - 1.5, y1 - 1.6, "❄", ha="center", va="center", size=7.5, color="#3b82c4",
            fontfamily="DejaVu Sans", zorder=8)


def wave(x, y, w, amp, color, seed, lw=0.4):
    t = np.linspace(0, 1, 300)
    rng = np.random.default_rng(seed)
    env = 0.35 + 0.65 * np.abs(np.sin((2.0 + rng.random()) * np.pi * t))
    ax.plot(x + w * t, y + amp * env * np.sin(2 * np.pi * (12 + 4 * rng.random()) * t), color=color, lw=lw,
            zorder=4)


def video_icon(x, y):
    for i, off in enumerate([1.6, 0.8, 0.0]):
        ax.add_patch(Rectangle((x + off, y - 2.8 + off), 6.2, 4.4, fc=["#d9d4c7", "#e6e1d3", "#f3eee0"][i],
                               ec=MUTED, lw=0.5, zorder=3 + i))
    ax.add_patch(plt.Polygon([[x + 0.1, y - 2.7], [x + 2.2, y - 0.4], [x + 3.4, y - 1.4], [x + 6.1, y - 2.7]],
                             fc="#a7b79a", ec="none", zorder=6))
    for dx, hgt in [(2.6, 1.6), (3.4, 2.2), (4.2, 1.4)]:        # a small fire on the hill
        ax.add_patch(plt.Polygon([[x + dx - 0.45, y - 1.6], [x + dx, y - 1.6 + hgt], [x + dx + 0.45, y - 1.6]],
                                 fc="#e0782f", ec="none", zorder=7))


# =========================================================================================== Stage 1
S1Y0, S1Y1 = 50.0, 84.0
box(1.0, S1Y0, 154.0, S1Y1 - S1Y0, "", fc="#fcfcfc", ec="#c9c9c9", lw=0.6, r=1.5, z=0)
text(3.0, 88.0, bold("Stage 1 · Detect"), size=8.0, ha="left")

yV, yA = 76.0, 58.0
yM = (yV + yA) / 2

# inputs
video_icon(3.0, yV)
text(13.5, yV, "Video", ha="left", size=6.2)
wave(3.0, yA, 8.4, 2.4, AUD_EC, seed=1)
text(13.5, yA, "Audio", ha="left", size=6.2)
text(11.5, yM, "309 class names\n“male speech”, …", size=5.6, color=TXT_EC, style="italic")

# encoder
EX0, EX1 = 33.0, 49.0
box(EX0, yA - 5.0, EX1 - EX0, yV - yA + 10.0, bold("PE-AV") + "\nencoders", fc=FROZEN_FC, ec=FROZEN_EC,
    size=6.4)
frozen(EX1, yV + 5.0)
arrow([(20.5, yV), (EX0, yV)])
arrow([(20.5, yA), (EX0, yA)])
arrow([(22.0, yM), (EX0, yM)], color=TXT_EC)

# A / V decoders
DX0, DX1 = 55.0, 84.0
box(DX0, yV - 5.0, DX1 - DX0, 10.0, bold("Video decoder") + "\ncan the source be seen?", fc=VID_FC, ec=VID_EC,
    lw=0.9, size=6.0)
box(DX0, yA - 5.0, DX1 - DX0, 10.0, bold("Audio decoder") + "\ncan the sound be heard?", fc=AUD_FC, ec=AUD_EC,
    lw=0.9, size=6.0)
arrow([(EX1, yV), (DX0, yV)], color=VID_EC, lw=0.9)
arrow([(EX1, yA), (DX0, yA)], color=AUD_EC, lw=0.9)

# off-screen decoder
FX0, FX1 = 88.5, 115.5
FC = (FX0 + FX1) / 2
box(FX0, yM - 5.5, FX1 - FX0, 11.0, bold("Off-screen decoder") + "\nheard, but not seen?", fc=OFF_FC,
    ec=OFF_EC, lw=0.9, size=6.0)
arrow([(DX1, yV), (FC, yV), (FC, yM + 5.5)], color=VID_EC, lw=0.9)
arrow([(DX1, yA), (FC, yA), (FC, yM - 5.5)], color=AUD_EC, lw=0.9)

# output: off-screen score per class
OX0, OX1 = 120.0, 153.0
OY0, OY1 = yM - 8.0, yM + 8.0
box(OX0, OY0, OX1 - OX0, OY1 - OY0, "", fc="white", ec=OFF_EC, lw=0.9)
arrow([(FX1, yM), (OX0, yM)], color=OFF_EC, lw=0.9)
text((OX0 + OX1) / 2, OY1 - 3.0, bold("Off-screen score"), size=6.3)
rows = [("male speech", 0.79, True), ("fire crackling", 0.13, False), ("fire truck siren", 0.02, False)]
BX0, BW = 139.0, 8.0
for i, (name, o, off) in enumerate(rows):
    y = OY1 - 7.0 - i * 3.2
    col = OFF_EC if off else INK
    wt = "bold" if off else "normal"
    text(OX0 + 1.5, y, name, size=5.6, ha="left", color=col, weight=wt)
    ax.add_patch(Rectangle((BX0, y - 0.9), BW, 1.8, fc="#f1ecf5", ec="none", zorder=3))
    ax.add_patch(Rectangle((BX0, y - 0.9), BW * o, 1.8, fc=OFF_EC if off else "#b9a3c9", ec="none", zorder=4))
    text(OX1 - 0.8, y, f"{o:.2f}", size=5.6, ha="right", color=col, weight=wt)

# =========================================================================================== Stage 2
S2Y0, S2Y1 = 11.5, 36.0
box(1.0, S2Y0, 154.0, S2Y1 - S2Y0, "", fc="#fcfcfc", ec="#c9c9c9", lw=0.6, r=1.5, z=0)
text(3.0, 40.0, bold("Stage 2 · Separate"), size=8.0, ha="left")

yS = 23.5

# inputs: the clip's audio and the off-screen class name from Stage 1
wave(4.0, yS + 4.5, 8.4, 2.4, AUD_EC, seed=1)
text(14.5, yS + 4.5, "Audio", ha="left", size=6.2)
box(3.0, yS - 8.0, 21.0, 7.0, "", fc="white", ec=OFF_EC, lw=0.8)
text(13.5, yS - 3.6, "“male speech”", size=6.0, color=OFF_EC, weight="bold")
text(13.5, yS - 6.1, "from Stage 1", size=5.2, color=OFF_EC, style="italic")

# SAM Audio
SX0, SX1 = 55.0, 85.0
box(SX0, yS - 8.0, SX1 - SX0, 16.0, bold("SAM Audio") + "\npull the named sound out", fc=S2_FC, ec=S2_EC,
    lw=0.9, size=6.2)
frozen(SX1, yS + 8.0)
arrow([(21.0, yS + 4.5), (SX0, yS + 4.5)], color=AUD_EC, lw=0.9)
arrow([(24.0, yS - 4.5), (SX0, yS - 4.5)], color=OFF_EC, lw=0.9)

# output: cleaned audio
CX0, CX1 = 116.0, 146.0
box(CX0, yS - 8.0, CX1 - CX0, 16.0, "", fc="white", ec=INK, lw=1.0)
text((CX0 + CX1) / 2, yS + 4.0, bold("Cleaned clip"), size=6.3)
wave(CX0 + 6.0, yS - 2.0, CX1 - CX0 - 12.0, 2.0, AUD_EC, seed=3, lw=0.4)
arrow([(SX1, yS), (CX0, yS)], color=S2_EC, lw=0.9)

out = Path(__file__).resolve().parents[2] / "docs" / "figures" / "overview_pipeline"
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".svg"))
fig.savefig(out.with_suffix(".png"), dpi=300)
print(out.with_suffix(".png"))
