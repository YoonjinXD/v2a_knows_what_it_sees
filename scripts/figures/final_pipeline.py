"""Paper figure for the talk: the final two-stage pipeline (Stage 1 detect, Stage 2 remove).

    .venv/bin/python scripts/figures/final_pipeline.py   ->  docs/figures/final_pipeline.{pdf,png,svg}

Stage 1 is the best setting so far (v1_r5_off_mixup): frozen PE-AV encoders, class-query Audio and Video
decoders, and the off-screen decoder that learns a correction Δ to the product rule
(src/v2a_offscreen/models/stage1.py). The sync decoder (v2) is left out: round 1 did not learn sync.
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

W, H = 180.0, 86.0           # canvas units; 20 units = 1 inch
fig = plt.figure(figsize=(W / 20, H / 20))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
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


def oplus(x, y, r=1.3):
    ax.add_patch(plt.Circle((x, y), r, fc="white", ec=INK, lw=0.7, zorder=4))
    ax.plot([x - r * 0.6, x + r * 0.6], [y, y], color=INK, lw=0.7, zorder=5)
    ax.plot([x, x], [y - r * 0.6, y + r * 0.6], color=INK, lw=0.7, zorder=5)


yV, yA, yO = 63.0, 43.0, 23.0     # rows: video, audio, text / off-screen decoder
DX0, DX1 = 67.0, 88.0             # decoders

# ------------------------------------------------------------------------------------------- bands
box(1.0, 4.0, 133.0, 76.0, "", fc="#fcfcfc", ec="#c9c9c9", lw=0.6, r=1.5, z=0)
box(137.0, 4.0, 42.0, 76.0, "", fc="#fbfbfe", ec="#c9c9c9", lw=0.6, r=1.5, z=0)
text(3.0, 83.0, r"$\bf{Stage\ 1\ \cdot\ Detect}$   which of the 309 classes are heard but not seen", size=7.6,
     ha="left")
text(139.0, 83.0, r"$\bf{Stage\ 2\ \cdot\ Remove}$   frozen tools only", size=7.6, ha="left")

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
text(36.75, 69.6, "frozen, 2.2 B params", size=5.4, color=MUTED)
for y, title in [(yV, "Video\\ encoder"), (yA, "Audio\\ encoder"), (yO, "Text\\ encoder")]:
    box(26.5, y - 4.0, 20.5, 8.0, f"$\\bf{{{title}}}$", fc=FROZEN_FC, ec=FROZEN_EC, size=6.2)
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
ax.plot([47.0, DX0], [yO, yO], color=TXT_EC, lw=0.9, zorder=1)
text(55.5, yO - 2.6, "$Q$: 309 class queries", size=5.2, color=TXT_EC)

BUS_V, BUS_A, BUS_Q = 61.0, 62.8, 64.6
# class queries to every decoder (green bus)
ax.plot([BUS_Q, BUS_Q], [yO, yV - 2.5], color=TXT_EC, lw=0.9, zorder=2, solid_capstyle="butt",
        path_effects=HALO)
arrow([(BUS_Q, yV - 2.5), (DX0, yV - 2.5)], color=TXT_EC, lw=0.9)
arrow([(BUS_Q, yA - 2.5), (DX0, yA - 2.5)], color=TXT_EC, lw=0.9)
arrow([(BUS_Q, yO), (DX0, yO)], color=TXT_EC, lw=0.9)
# tokens to their own decoder
arrow([(TX + 8.8, yV + 0.5), (DX0, yV + 0.5)], color=VID_EC, lw=0.9, z=3, halo=True)
arrow([(TX + 8.8, yA + 0.5), (DX0, yA + 0.5)], color=AUD_EC, lw=0.9, z=3, halo=True)
# and both token streams to the off-screen decoder
ax.plot([BUS_V, BUS_V], [yV + 0.5, yO + 3.0], color=VID_EC, lw=0.9, zorder=3, path_effects=HALO)
arrow([(BUS_V, yO + 3.0), (DX0, yO + 3.0)], color=VID_EC, lw=0.9, z=3, halo=True)
ax.plot([BUS_A, BUS_A], [yA + 0.5, yO + 1.5], color=AUD_EC, lw=0.9, zorder=4, path_effects=HALO)
arrow([(BUS_A, yO + 1.5), (DX0, yO + 1.5)], color=AUD_EC, lw=0.9, z=4, halo=True)

# ------------------------------------------------------------------------------------- decoders
DW = DX1 - DX0
box(DX0, yV - 5.0, DW, 10.0, "$\\bf{Video\\ decoder}$\nsees video only\ncan class $k$ be seen?",
    fc=VID_FC, ec=VID_EC, lw=0.9, size=5.9)
box(DX0, yA - 5.0, DW, 10.0, "$\\bf{Audio\\ decoder}$\nhears audio only\ncan class $k$ be heard?",
    fc=AUD_FC, ec=AUD_EC, lw=0.9, size=5.9)
box(DX0, yO - 5.0, DW, 10.0, "$\\bf{Off\\text{-}screen\\ decoder}$\naudio + video\nlearns a correction $\\Delta_k$",
    fc=OFF_FC, ec=OFF_EC, lw=0.9, size=5.9)
text((DX0 + DX1) / 2, yO - 7.6, "class-query transformers, 2 layers, d = 512", size=5.0, color=MUTED)

# --------------------------------------------------------------------------------------- decision
PX0, PX1, PY = 92.0, 110.0, (yV + yA) / 2
PC = (PX0 + PX1) / 2
arrow([(DX1, yV), (PC, yV), (PC, PY + 4.0)], color=VID_EC, lw=0.9)
text(DX1 + 1.0, yV + 1.8, "$V_k = \\sigma(z^V_k)$", size=6.0, color=VID_EC, ha="left")
arrow([(DX1, yA), (PC, yA), (PC, PY - 4.0)], color=AUD_EC, lw=0.9)
text(DX1 + 1.0, yA - 1.8, "$A_k = \\sigma(z^A_k)$", size=6.0, color=AUD_EC, ha="left")
box(PX0, PY - 4.0, PX1 - PX0, 8.0, "product rule\n$\\mathrm{logit}\\,[\\,A_k\\,(1 - V_k)\\,]$",
    fc="white", ec=INK, size=5.9)
OPX = 114.5
oplus(OPX, PY)
arrow([(PX1, PY), (OPX - 1.3, PY)])
arrow([(DX1, yO), (OPX, yO), (OPX, PY - 1.3)], color=OFF_EC, lw=0.9)
text(DX1 + 1.0, yO + 1.8, "$\\Delta_k$  (0 at start)", size=6.0, color=OFF_EC, ha="left")

OX0, OX1 = 118.0, 132.5
OC = (OX0 + OX1) / 2
box(OX0, PY - 7.0, OX1 - OX0, 14.0, "", fc=OFF_FC, ec=OFF_EC, lw=0.9)
text(OC, PY + 4.0, r"$O_k = \sigma(z^{\mathrm{off}}_k)$", size=6.0)
text(OC, PY + 0.2, "off-screen if", size=5.8)
text(OC, PY - 2.3, r"$O_k \geq t_O$", size=6.0)
text(OC, PY - 5.0, "one $t_O$, tuned on val", size=4.8, color=MUTED)
arrow([(OPX + 1.3, PY), (OX0, PY)])

RY0, RY1 = 18.0, 37.0
RY = (RY0 + RY1) / 2
arrow([(OC, PY - 7.0), (OC, RY1)])
box(OX0, RY0, OX1 - OX0, RY1 - RY0, "", fc="white", ec=INK, lw=0.7)
text(OC, RY1 - 2.6, "example clip", size=5.0, color=MUTED)
text(OX0 + 1.0, RY1 - 6.4, "“male speech”", size=5.5, ha="left", style="italic", color=OFF_EC)
text(OX0 + 1.0, RY1 - 9.0, "→ off-screen", size=5.4, ha="left", color=OFF_EC, weight="bold")
text(OX0 + 1.0, RY1 - 13.4, "“fire crackling”", size=5.5, ha="left", style="italic", color=MUTED)
text(OX0 + 1.0, RY1 - 16.0, "→ on-screen, keep", size=5.4, ha="left", color=MUTED)

# ---------------------------------------------------------------------------------------- Stage 2
SX0, SX1 = 141.0, 175.0
SC = (SX0 + SX1) / 2
steps = [
    ("Stem separator", "speech / music / effects"),
    ("PE-A-Frame", "when is the sound? → span"),
    ("SAM Audio", "pull the named sound out"),
    ("Verifier", "target gone, rest intact?"),
]
ys = [66.0, 54.0, 42.0, 30.0]
for (title, body), y in zip(steps, ys):
    box(SX0, y - 3.8, SX1 - SX0, 7.6, f"$\\bf{{{title.replace(' ', chr(92) + ' ').replace('-', chr(92) + 'text{-}')}}}$\n{body}",
        fc=S2_FC, ec=S2_EC, lw=0.8, size=5.8)
for a, b in zip(ys[:-1], ys[1:]):
    arrow([(SC, a - 3.8), (SC, b + 3.8)], color=S2_EC)

# Stage 1 -> Stage 2: audio + off-screen class names
arrow([(OX1, RY), (135.5, RY), (135.5, ys[0]), (SX0, ys[0])], lw=0.9)
text(135.2, 47.0, "audio + off-screen names", size=5.2, color=INK, rotation=90, ha="right",
     bbox=dict(fc="#fcfcfc", ec="none", pad=0.6))

box(SX0 - 2.0, 9.0, 21.0, 9.5, "$\\bf{Cleaned\\ clip}$\nvideo + on-screen\nsound only",
    fc="white", ec=INK, lw=0.8, size=5.6)
box(SX0 + 21.5, 9.0, 14.5, 9.5, "$\\bf{Dropped}$\nnot used", fc="white", ec=MUTED, lw=0.6, ls=(0, (2, 1.5)),
    size=5.6, color=MUTED)
arrow([(SC - 7.0, ys[-1] - 3.8), (SC - 7.0, 18.5)], color=INK)
text(SC - 6.2, 22.3, "pass", size=5.2, ha="left")
arrow([(SC + 9.5, ys[-1] - 3.8), (SC + 9.5, 18.5)], color=MUTED, ls=(0, (2, 1.5)))
text(SC + 10.3, 22.3, "fail", size=5.2, ha="left", color=MUTED)

# ------------------------------------------------------------------------------------------ legend
LY = 10.0
box(3.0, LY - 1.3, 3.6, 2.6, "", fc=FROZEN_FC, ec=FROZEN_EC, lw=0.6)
text(7.6, LY, "frozen", size=5.6, ha="left")
for i, (fc, ec) in enumerate([(AUD_FC, AUD_EC), (VID_FC, VID_EC), (OFF_FC, OFF_EC)]):
    box(17.0 + i * 4.2, LY - 1.3, 3.6, 2.6, "", fc=fc, ec=ec, lw=0.7)
text(30.4, LY, "trained: BCE on VGGSounder labels (audible, visible, off-screen) + mixup", size=5.6, ha="left")
text(30.4, LY - 3.6, "$z^{\\mathrm{off}}_k = \\mathrm{logit}[A_k(1-V_k)] + \\Delta_k$;  the off-screen loss does not update the A / V decoders",
     size=5.4, ha="left", color=MUTED)

out = Path(__file__).resolve().parents[2] / "docs" / "figures" / "final_pipeline"
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".svg"))
fig.savefig(out.with_suffix(".png"), dpi=300)
print(out.with_suffix(".png"))
