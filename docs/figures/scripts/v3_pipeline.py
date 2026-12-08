"""Paper figure for the talk: the two-stage pipeline with the v3 off-screen decoder.

    .venv/bin/python docs/figures/scripts/v3_pipeline.py   ->  docs/figures/v3_pipeline.{pdf,png,svg}

Stage 1 is v3 (docs/v3_design.md): frozen PE-AV encoders; class-query Audio and Video decoders (trained as in v1,
then frozen) answer each class; a new off-screen decoder takes the class text as query and all 618 answers as
keys / values and outputs O_k directly, with no product rule. Same style as final_pipeline.py, Stage 1 only.
Stage 2 follows docs/project_overview.md section 7 (frozen tools only). Same style as stage1_architecture.py.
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
S2_FC, S2_EC = "#ecebf8", "#5b55a8"

W, H = 156.0, 86.0
Y0 = 10.0                     # bottom of the canvas (the legend is gone)           # canvas units; 20 units = 1 inch
fig = plt.figure(figsize=(W / 20, (H - Y0) / 20))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(Y0, H)
ax.set_aspect("equal")
ax.axis("off")
HALO = [pe.withStroke(linewidth=3.2, foreground="white")]   # leaves a gap where a line crosses another


def box(x, y, w, h, text="", fc="white", ec=INK, lw=0.7, ls="-", r=0.8, size=6.5, weight="normal",
        color=INK, z=2, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", size=size, weight=weight, color=color,
                zorder=z + 1, linespacing=1.3, **kw)


def arrow(pts, color=INK, lw=0.7, ls="-", z=1, halo=False):
    """Polyline through pts with an arrowhead at the end."""
    pts = list(pts)
    eff = HALO if halo else None
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt",
                path_effects=eff)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=5, color=color, lw=lw,
                                 ls=ls, zorder=z, shrinkA=0, shrinkB=0, path_effects=eff))


def text(x, y, s, size=6.5, color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, size=size, color=color, ha=ha, va=va, linespacing=1.3, zorder=6, **kw)


def strip(x, y, n, cw, ch, fc, ec, fade=None):
    for i in range(n):
        ax.add_patch(Rectangle((x + i * cw, y), cw, ch, fc=fc, ec=ec, lw=0.4,
                               alpha=1.0 if fade is None else fade[i], zorder=3))


def frozen(x1, y1):
    """Snowflake at the top-right corner (x1, y1) of a frozen box."""
    ax.text(x1 - 1.5, y1 - 1.6, "\u2744", ha="center", va="center", size=7.5, color="#3b82c4",
            fontfamily="DejaVu Sans", zorder=8)


def oplus(x, y, r=1.3):
    ax.add_patch(plt.Circle((x, y), r, fc="white", ec=INK, lw=0.7, zorder=4))
    ax.plot([x - r * 0.6, x + r * 0.6], [y, y], color=INK, lw=0.7, zorder=5)
    ax.plot([x, x], [y - r * 0.6, y + r * 0.6], color=INK, lw=0.7, zorder=5)


yV, yA, yO = 63.0, 23.0, 43.0     # rows: video (top), audio (bottom), text / off-screen decoder (middle)
DX0, DX1 = 67.0, 88.0             # decoders

# ------------------------------------------------------------------------------------------- bands
box(1.0, 12.0, 154.0, 68.0, "", fc="#fcfcfc", ec="#c9c9c9", lw=0.6, r=1.5, z=0)
text(3.0, 83.0, r"$\bf{Stage\ 1\ \cdot\ Detect}$   which of the 309 classes are heard but not seen", size=7.6,
     ha="left")

# ------------------------------------------------------------------------------------------ inputs
for i, off in enumerate([1.6, 0.8, 0.0]):
    ax.add_patch(Rectangle((3.0 + off, yV - 2.8 + off), 6.2, 4.4, fc=["#d9d4c7", "#e6e1d3", "#f3eee0"][i],
                           ec=MUTED, lw=0.5, zorder=3 + i))
ax.add_patch(plt.Polygon([[3.1, yV - 2.7], [5.2, yV - 0.4], [6.4, yV - 1.4], [9.1, yV - 2.7]], fc="#a7b79a",
                         ec="none", zorder=6))
for dx, hgt in [(5.6, 1.6), (6.4, 2.2), (7.2, 1.4)]:          # a small fire on the hill
    ax.add_patch(plt.Polygon([[dx - 0.45, yV - 1.6], [dx, yV - 1.6 + hgt], [dx + 0.45, yV - 1.6]],
                             fc="#e0782f", ec="none", zorder=7))
text(13.0, yV, "Video, 10 s\n30 fps, 336×336", ha="left", size=5.8)

t = np.linspace(0, 1, 400)
env = 0.35 + 0.65 * np.abs(np.sin(2.6 * np.pi * t)) * (0.6 + 0.4 * np.sin(9 * np.pi * t) ** 2)
wave = env * np.sin(2 * np.pi * 34 * t) * np.cos(2 * np.pi * 3 * t + 0.4)
ax.plot(3.0 + 8.4 * t, yA + 2.4 * wave, color=AUD_EC, lw=0.4, zorder=3)
text(13.0, yA, "Audio, 10 s\n48 kHz mono", ha="left", size=5.8)

box(2.5, yO - 4.5, 20.0, 9.0, "", fc="white", ec=TXT_EC, lw=0.6)
text(12.5, yO + 2.1, "“fire crackling”", size=5.8, style="italic")
text(12.5, yO - 0.1, "“male speech”  …", size=5.8, style="italic")
text(12.5, yO - 2.6, "309 class names", size=5.5, color=MUTED)

# --------------------------------------------------------------------------------------- PE-AV
box(25.0, 15.0, 23.5, 59.5, "", fc="#f7f7f7", ec=FROZEN_EC, lw=0.6, ls=(0, (3, 2)), r=1.2, z=1)
text(36.75, 72.0, "PE-AV encoders", size=6.2, weight="bold", color=MUTED)
text(36.75, 69.6, "2.2 B params", size=5.4, color=MUTED)
for y, title in [(yV, "Video\\ encoder"), (yA, "Audio\\ encoder"), (yO, "Text\\ encoder")]:
    box(26.5, y - 4.0, 20.5, 8.0, f"$\\bf{{{title}}}$", fc=FROZEN_FC, ec=FROZEN_EC, size=6.2)
    frozen(47.0, y + 4.0)
arrow([(20.5, yV), (26.5, yV)])
arrow([(20.5, yA), (26.5, yA)])
arrow([(22.5, yO), (26.5, yO)])

# ------------------------------------------------------------------------------- tokens, queries
fade = np.r_[np.ones(6), [0.55, 0.3]]
TX = 50.5
for y, fc, ec, name, note in [(yV, VID_FC, VID_EC, "X^{V}", "300 frame tokens"),
                              (yA, AUD_FC, AUD_EC, "X^{A}", "250 audio tokens")]:
    arrow([(47.0, y), (TX - 0.2, y)])
    strip(TX, y - 1.0, 8, 1.1, 2.0, fc, ec, fade=fade)
    text(TX + 4.4, y + 3.0, f"${name}$", size=6.4)
    text(TX + 4.4, y - 3.0, note, size=5.0, color=MUTED)
text(55.5, yO - 2.6, "$Q$: 309 class queries", size=5.2, color=TXT_EC)

BUS_Q = 62.5
# class queries to the Audio / Video decoders (green bus)
ax.plot([BUS_Q, BUS_Q], [yA + 2.5, yV - 2.5], color=TXT_EC, lw=0.9, zorder=2, solid_capstyle="butt")
arrow([(BUS_Q, yV - 2.5), (DX0, yV - 2.5)], color=TXT_EC, lw=0.9)
arrow([(BUS_Q, yA + 2.5), (DX0, yA + 2.5)], color=TXT_EC, lw=0.9)
# tokens to their own decoder
arrow([(TX + 8.8, yV + 0.5), (DX0, yV + 0.5)], color=VID_EC, lw=0.9, z=3, halo=True)
arrow([(TX + 8.8, yA + 0.5), (DX0, yA + 0.5)], color=AUD_EC, lw=0.9, z=3, halo=True)

# ------------------------------------------------------------------------------------- decoders
DW = DX1 - DX0
box(DX0, yV - 5.0, DW, 10.0, "$\\bf{Video\\ decoder}$\nsees video only\ncan class $k$ be seen?",
    fc=VID_FC, ec=VID_EC, lw=0.9, size=5.9)
box(DX0, yA - 5.0, DW, 10.0, "$\\bf{Audio\\ decoder}$\nhears audio only\ncan class $k$ be heard?",
    fc=AUD_FC, ec=AUD_EC, lw=0.9, size=5.9)
text((DX0 + DX1) / 2, yA - 7.6, "class-query transformers, 2 layers, d = 512", size=5.0, color=MUTED)

# -------------------------------------------------------------------- v3 off-screen decoder
PY = (yV + yA) / 2
FX0, FX1 = 91.0, 114.0
box(FX0, PY - 6.0, FX1 - FX0, 12.0,
    "$\\bf{Off\\text{-}screen\\ decoder}$\nquery: class text + its $A_k$, $V_k$\nkey, value: all 618 answers",
    fc=OFF_FC, ec=OFF_EC, lw=0.9, size=5.8)
FC = (FX0 + FX1) / 2
arrow([(DX1, yV), (FC, yV), (FC, PY + 6.0)], color=VID_EC, lw=0.9)
text(DX1 + 1.0, yV + 1.8, "$V_1 \\ldots V_{309}$", size=6.0, color=VID_EC, ha="left")
arrow([(DX1, yA), (FC, yA), (FC, PY - 6.0)], color=AUD_EC, lw=0.9)
text(DX1 + 1.0, yA - 1.8, "$A_1 \\ldots A_{309}$", size=6.0, color=AUD_EC, ha="left")
arrow([(47.0, yO), (FX0, yO)], color=TXT_EC, lw=0.9)

OX0, OX1 = 119.0, 153.0
OY0, OY1 = PY - 7.5, PY + 7.5
box(OX0, OY0, OX1 - OX0, OY1 - OY0, "", fc="white", ec=OFF_EC, lw=0.9)
arrow([(FX1, PY), (OX0, PY)], color=OFF_EC, lw=0.9)
text((OX0 + OX1) / 2, OY1 - 2.8, r"$\bf{Off\text{-}screen\ score}$  $O_k$", size=6.2)
BX0, BW = 140.0, 7.0                      # score bars
rows = [("male speech, man speaking", 0.79, True), ("fire crackling", 0.13, False),
        ("fire truck siren", 0.02, False)]
for i, (name, o, off) in enumerate(rows):
    y = OY1 - 6.6 - i * 3.0
    col = OFF_EC if off else INK
    text(OX0 + 1.2, y, name, size=5.3, ha="left", color=col, weight="bold" if off else "normal")
    ax.add_patch(Rectangle((BX0, y - 0.9), BW, 1.8, fc="#f1ecf5", ec="none", zorder=3))
    ax.add_patch(Rectangle((BX0, y - 0.9), BW * o, 1.8, fc=OFF_EC if off else "#b9a3c9", ec="none", zorder=4))
    text(OX1 - 0.8, y, f"{o:.2f}", size=5.3, ha="right", color=col, weight="bold" if off else "normal")

out = Path(__file__).resolve().parents[3] / "docs" / "figures" / "v3_pipeline"
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".svg"))
fig.savefig(out.with_suffix(".png"), dpi=300)
print(out.with_suffix(".png"))
