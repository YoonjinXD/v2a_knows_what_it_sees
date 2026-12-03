"""Paper figure: the Stage 1 A + V baseline (class-query decoders on frozen PE-AV tokens).

    .venv/bin/python scripts/figures/stage1_architecture.py   ->  docs/figures/stage1_architecture.{pdf,png}

Every number in the figure is read off the code: src/v2a_offscreen/encoders/pe_av.py (what is cached),
models/query_decoder.py (decoder + readout), configs/model/v1_av.yaml (d_model 512, 2 layers, 8 heads) and
data/models/pe-av-large/config.json (encoder depths, DAC hop 1920 at 48 kHz = 25 tokens/s).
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
TXT_FC, TXT_EC = "#e2f1e4", "#3e8d4f"
OFF_FC, OFF_EC = "#efe3f6", "#7d3fa0"
OP_FC = "#ffffff"

W, H = 144.0, 100.0          # canvas units; 20 units = 1 inch
fig = plt.figure(figsize=(W / 20, H / 20))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")


def box(x, y, w, h, text="", fc="white", ec=INK, lw=0.7, ls="-", r=0.8, size=6.5, weight="normal",
        color=INK, z=2, ha="center", tx=None, ty=None, **kw):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls,
                       zorder=z)
    ax.add_patch(p)
    if text:
        ax.text(x + w / 2 if tx is None else tx, y + h / 2 if ty is None else ty, text, ha=ha, va="center",
                size=size, weight=weight, color=color, zorder=z + 1, linespacing=1.25, **kw)
    return p


def arrow(pts, color=INK, lw=0.7, ls="-", head=True, z=1):
    """Polyline through pts with an arrowhead at the end."""
    pts = list(pts)
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>" if head else "-", mutation_scale=5,
                                 color=color, lw=lw, ls=ls, zorder=z, shrinkA=0, shrinkB=0))


def text(x, y, s, size=6.5, color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, size=size, color=color, ha=ha, va=va, linespacing=1.25, zorder=5, **kw)


def strip(x, y, n, cw, ch, fc, ec, vertical=False, fade=None):
    """A row (or column) of n cells standing for a token sequence or a vector."""
    for i in range(n):
        a = 1.0 if fade is None else fade[i]
        rx, ry = (x, y + i * ch) if vertical else (x + i * cw, y)
        ax.add_patch(Rectangle((rx, ry), cw, ch, fc=fc, ec=ec, lw=0.4, alpha=a, zorder=3))


def oplus(x, y, r=1.1):
    ax.add_patch(plt.Circle((x, y), r, fc=OP_FC, ec=INK, lw=0.7, zorder=4))
    ax.plot([x - r * 0.6, x + r * 0.6], [y, y], color=INK, lw=0.7, zorder=5)
    ax.plot([x, x], [y - r * 0.6, y + r * 0.6], color=INK, lw=0.7, zorder=5)


def panel_label(x, y, s):
    text(x, y, s, size=7.5, ha="left", weight="bold")


# ------------------------------------------------------------------------------------------------ (a)
panel_label(1, 97.6, "(a)  Pipeline: frozen PE-AV encoders, two trained class-query decoders")
yV, yT, yA = 86.5, 74.5, 62.5      # row centres: video, text, audio
ENC_X0, ENC_X1 = 28.0, 63.5        # encoder boxes
TOK_X = 69.0                       # token strips
DX, DW = 90.0, 22.0                # decoders
OX, OW = 117.0, 26.0               # off-screen box

# inputs ------------------------------------------------------------------
for i, off in enumerate([1.6, 0.8, 0.0]):
    ax.add_patch(Rectangle((1.8 + off, yV - 2.8 + off), 5.8, 4.2, fc=["#d9d4c7", "#e6e1d3", "#f3eee0"][i],
                           ec=MUTED, lw=0.5, zorder=3 + i))
ax.add_patch(plt.Polygon([[1.9, yV - 2.7], [4.4, yV - 0.1], [5.9, yV - 1.3], [7.5, yV - 2.7]], fc="#a7b79a",
                         ec="none", zorder=6))
ax.add_patch(plt.Circle((6.4, yV + 0.5), 0.55, fc="#e7b04b", ec="none", zorder=6))
text(11.2, yV, "Video, 10 s\n300 frames\n30 fps, 336×336", ha="left", size=5.8)
t = np.linspace(0, 1, 400)
env = 0.35 + 0.65 * np.abs(np.sin(2.6 * np.pi * t)) * (0.6 + 0.4 * np.sin(9 * np.pi * t) ** 2)
wave = env * np.sin(2 * np.pi * 34 * t) * np.cos(2 * np.pi * 3 * t + 0.4)
ax.plot(1.8 + 7.8 * t, yA + 2.4 * wave, color=AUD_EC, lw=0.4, zorder=3)
text(11.2, yA, "Audio, 10 s\nwaveform\n48 kHz mono", ha="left", size=5.8)
box(1.5, yT - 4.2, 22.0, 8.4, "", fc="white", ec=TXT_EC, lw=0.6)
text(12.5, yT + 1.9, "“dog barking”", size=5.8, style="italic")
text(12.5, yT - 0.2, "“male speech”   …", size=5.8, style="italic")
text(12.5, yT - 2.5, "309 class names", size=5.6, color=MUTED)

# PE-AV (frozen) ----------------------------------------------------------
box(26.5, 50.2, 38.5, 44.6, "", fc="#f7f7f7", ec=FROZEN_EC, lw=0.6, ls=(0, (3, 2)), r=1.2, z=1)
text(45.75, 93.0, "PE-AV  (frozen, 2.2 B parameters)", size=6.3, weight="bold", color=MUTED)
for y, title, body in [
    (yV, "Video\\ encoder", "PE-Core-L ViT on each frame (1024-d)\n→ 4-layer temporal transformer"),
    (yT, "Text\\ encoder", "ModernBERT [CLS], mean of 3 prompts\n→ audio–text and video–text heads"),
    (yA, "Audio\\ encoder", "DAC conv encoder (hop 1920 → 25 Hz)\n→ 28-layer transformer"),
]:
    box(ENC_X0, y - 4.3, ENC_X1 - ENC_X0, 8.6, f"$\\bf{{{title}}}$\n{body}", fc=FROZEN_FC, ec=FROZEN_EC,
        size=5.9)
box(ENC_X0, 51.4, ENC_X1 - ENC_X0, 4.4, "AV fusion encoder (6 layers): not used in this baseline",
    fc="white", ec=FROZEN_EC, ls=(0, (2, 1.5)), lw=0.6, size=5.3, color=MUTED)

arrow([(9.0, yV - 3.6), (9.0, yV - 3.6)]) if False else None
arrow([(23.8, yV), (ENC_X0, yV)])
arrow([(23.5, yT), (ENC_X0, yT)])
arrow([(23.8, yA), (ENC_X0, yA)])

# tokens and queries -----------------------------------------------------
fade = np.r_[np.ones(7), [0.55, 0.3]]
tc = TOK_X + 9 * 1.3 / 2
for y, fc, ec, name, shape, note in [
    (yV, VID_FC, VID_EC, "X^{V}", "300\\times1792", "video tokens, 1 per frame"),
    (yA, AUD_FC, AUD_EC, "X^{A}", "250\\times1792", "audio tokens, 25 per s"),
]:
    strip(TOK_X, y + 0.6, 9, 1.3, 1.9, fc, ec, fade=fade)
    arrow([(ENC_X1, y + 1.55), (TOK_X - 0.3, y + 1.55)])
    text(tc, y + 4.3, note, size=5.4, color=MUTED)
    text(tc, y - 2.2, f"${name} \\in \\mathbb{{R}}^{{{shape}}}$", size=6)
    arrow([(TOK_X + 9 * 1.3 + 0.4, y + 1.55), (DX, y + 1.55)])
    text(84.2, y + 3.0, "K, V", size=5.3, color=MUTED)
text(tc, yT + 2.2, "$Q^{V}, Q^{A} \\in \\mathbb{R}^{309\\times1024}$", size=6)
text(tc, yT - 0.7, "class queries, fixed", size=5.4, color=MUTED)
ax.plot([ENC_X1, 67.6], [yT, yT], color=INK, lw=0.7, zorder=1)
ax.plot([81.4, 87.5], [yT, yT], color=TXT_EC, lw=0.7, zorder=1)
arrow([(87.5, yT), (87.5, yV - 2.0), (DX, yV - 2.0)], color=TXT_EC)
arrow([(87.5, yT), (87.5, yA - 1.0), (DX, yA - 1.0)], color=TXT_EC)
text(85.6, yV - 3.6, "Q$^{V}$", size=5.4, color=TXT_EC)
text(85.6, yA - 2.6, "Q$^{A}$", size=5.4, color=TXT_EC)

# decoders ---------------------------------------------------------------
box(DX, yV - 4.3, DW, 8.6, "$\\bf{Video\\ decoder}$\ntrained, 10.5 M params\nsees video tokens only",
    fc=VID_FC, ec=VID_EC, size=5.9)
box(DX, yA - 4.3, DW, 8.6, "$\\bf{Audio\\ decoder}$\ntrained, 10.5 M params\nsees audio tokens only",
    fc=AUD_FC, ec=AUD_EC, size=5.9)

# outputs ----------------------------------------------------------------
oc = OX + OW / 2
arrow([(DX + DW, yV), (oc, yV), (oc, yT + 4.3)], color=VID_EC)
arrow([(DX + DW, yA), (oc, yA), (oc, yT - 4.3)], color=AUD_EC)
text(113.4, yV + 2.0, "$V_k=\\sigma(z^{V}_k)$", size=6, color=VID_EC, ha="left")
text(113.4, yV - 2.0, "can class $k$ be seen?", size=5.2, color=MUTED, ha="left")
text(113.4, yA + 2.0, "$A_k=\\sigma(z^{A}_k)$", size=6, color=AUD_EC, ha="left")
text(113.4, yA - 2.0, "can class $k$ be heard?", size=5.2, color=MUTED, ha="left")
box(OX, yT - 4.3, OW, 8.6, "", fc=OFF_FC, ec=OFF_EC)
text(oc, yT + 1.6, "$O_k = A_k\\,(1 - V_k)$", size=7, color=OFF_EC)
text(oc, yT - 2.2, "off-screen score, $k = 1, \\dots, 309$", size=5.4, color=MUTED)

# legend -----------------------------------------------------------------
lx, ly = 90.0, 52.6
box(lx, ly - 1.0, 3.0, 2.0, fc=FROZEN_FC, ec=FROZEN_EC, r=0.3)
text(lx + 3.8, ly, "frozen", size=5.6, ha="left", color=MUTED)
box(lx + 12.0, ly - 1.0, 3.0, 2.0, fc=AUD_FC, ec=AUD_EC, r=0.3)
box(lx + 15.4, ly - 1.0, 3.0, 2.0, fc=VID_FC, ec=VID_EC, r=0.3)
text(lx + 19.2, ly, "trained (BCE on $A$ and $V$ labels)", size=5.6, ha="left", color=MUTED)

ax.plot([1, W - 1], [48.6, 48.6], color="#d0d0d0", lw=0.5)

# ------------------------------------------------------------------------------------------------ (b)
panel_label(1, 45.8, "(b)  Class-query decoder (same design for audio and video; shown for audio)")
yq, ym = 30.5, 10.0            # query path, memory path

box(1.5, yq - 4.0, 12.0, 8.0, "class queries\n$Q^{A}$: 309 × 1024\n(one per class)", fc=TXT_FC, ec=TXT_EC,
    size=5.7)
box(15.3, yq - 4.0, 8.0, 8.0, "LN +\nLinear\n1024→512", fc="white", size=5.6)
arrow([(13.5, yq), (15.3, yq)])
text(19.3, yq - 5.7, "slots $s_k$", size=5.2, color=MUTED)
text(19.3, yq - 7.6, "309×512", size=5.0, color=MUTED)
box(1.5, ym - 4.0, 12.0, 8.0, "audio tokens\n$X^{A}$: 250 × 1792\n(time steps)", fc=AUD_FC, ec=AUD_EC,
    size=5.7)
box(15.3, ym - 4.0, 8.0, 8.0, "LN +\nLinear\n1792→512", fc="white", size=5.6)
arrow([(13.5, ym), (15.3, ym)])
text(25.0, ym + 1.5, "memory $m_t$, 250×512", size=5.2, color=MUTED, ha="left")

Lx0 = 25.4
box_w, ln_w = 11.0, 2.6
blocks = [("Self-attention\n8 heads\nclass ↔ class", "white", INK),
          ("Cross-attention\n8 heads\nclass → time", AUD_FC, AUD_EC),
          ("Feed-forward\n512→2048→512\n(ReLU)", "white", INK)]
x = Lx0 + 2.6
first_x = x
arrow([(23.3, yq), (x, yq)])
cross_x = None
for label, fc, ec in blocks:
    box(x, yq - 4.0, ln_w, 8.0, "LN", fc="white", size=5.0, rotation=90)
    arrow([(x + ln_w, yq), (x + ln_w + 1.0, yq)])
    bx = x + ln_w + 1.0
    box(bx, yq - 5.0, box_w, 10.0, label, fc=fc, ec=ec, size=5.0)
    if fc == AUD_FC:
        cross_x = bx + box_w / 2
    px = bx + box_w + 2.0
    arrow([(bx + box_w, yq), (px - 1.1, yq)])
    oplus(px, yq)
    ax.plot([x - 0.9, x - 0.9, px], [yq, yq + 7.2, yq + 7.2], color=INK, lw=0.6, zorder=1)
    arrow([(px, yq + 7.2), (px, yq + 1.1)], lw=0.6)
    nxt = px + 3.0
    if label.startswith("Feed"):
        break
    arrow([(px + 1.1, yq), (nxt, yq)])
    x = nxt
Lx1 = px + 2.4
box(Lx0, 19.0, Lx1 - Lx0, 24.2, "", fc="#fafafa", ec=MUTED, ls=(0, (3, 2)), lw=0.6, r=1.2, z=0)
text(Lx0 + 1.2, 41.4, "Transformer decoder layer (pre-norm): d = 512, 8 heads of 64-d", size=5.4, ha="left",
     color=MUTED)
text(Lx1 - 1.2, 41.4, "× 2", size=7.5, ha="right", weight="bold")
arrow([(23.3, ym), (cross_x, ym), (cross_x, yq - 5.0)], color=AUD_EC)
text(cross_x + 0.8, 16.2, "K, V", size=5.4, color=AUD_EC, ha="left")

# after the stack: final LN, then H
arrow([(px + 1.1, yq), (Lx1 + 0.8, yq)])
box(Lx1 + 0.8, yq - 4.0, ln_w, 8.0, "LN", fc="white", size=5.0, rotation=90)
hx = Lx1 + ln_w + 2.8
arrow([(Lx1 + 0.8 + ln_w, yq), (hx, yq)])
strip(hx, yq - 4.5, 5, 1.6, 1.8, "#ffffff", INK, vertical=True)
text(hx + 0.8, yq + 6.0, "$H$", size=6.5)
text(hx + 0.8, yq - 6.4, "309×512", size=5.0, color=MUTED)
text(hx + 0.8, yq - 8.4, "$h_k$ = row $k$", size=5.0, color=MUTED)
arrow([(hx + 1.6, yq), (99.0, yq)])
text(97.4, yq + 1.7, "to (c)", size=5.0, color=MUTED)

text(1.5, 2.6,
     "Cross-attention, head $j$:   $\\alpha_{k,t} = \\mathrm{softmax}_t\\,"
     "[\\,(W_Q^{j} s_k)\\cdot(W_K^{j} m_t)\\,/\\,8\\,]$,   output$_k$ = $\\Sigma_t\\,\\alpha_{k,t}\\,W_V^{j} m_t$."
     "   Self-attention lets the 309 class slots exchange information.",
     size=5.3, color=MUTED, ha="left")

# ------------------------------------------------------------------------------------------------ (c)
SEP = 100.6
ax.plot([SEP, SEP], [6.0, 46.5], color="#d0d0d0", lw=0.5)
panel_label(SEP + 1.2, 45.8, "(c)  Readout for class $k$")

box(102.0, 33.5, 9.6, 7.0, "$q_k$\nclass $k$ text\n(1024)", fc=TXT_FC, ec=TXT_EC, size=5.5)
box(113.4, 33.5, 9.0, 7.0, "LN +\nLinear $W$\n1024→512", fc="white", size=5.5)
arrow([(111.6, 37.0), (113.4, 37.0)])
oplus(125.6, 37.0)
arrow([(122.4, 37.0), (124.5, 37.0)])
box(122.1, 25.6, 7.0, 5.2, "$u_k$ (512)\nlearned", fc="white", ec=INK, size=5.3)
arrow([(125.6, 30.8), (125.6, 35.9)])
arrow([(126.7, 37.0), (130.2, 37.0)])
strip(130.2, 33.0, 5, 1.6, 1.6, TXT_FC, TXT_EC, vertical=True)
text(131.0, 42.0, "$w_k$", size=6.5)

strip(130.2, 15.0, 5, 1.6, 1.6, "#ffffff", INK, vertical=True)
text(131.0, 13.2, "$h_k$ (512)", size=5.8)
arrow([(102.0, 19.0), (130.0, 19.0)])
text(115.6, 20.6, "from (b): decoder output, row $k$", size=5.2, color=MUTED)

cx, cy = 136.0, 27.0
ax.add_patch(plt.Circle((cx, cy), 1.5, fc="white", ec=INK, lw=0.7, zorder=4))
ax.plot([cx], [cy], marker="o", ms=1.6, color=INK, zorder=5)
arrow([(131.9, 35.5), (cx - 1.1, cy + 1.1)])
arrow([(131.9, 19.0), (cx - 1.1, cy - 1.1)])
arrow([(cx, cy - 1.5), (cx, 21.4)])
oplus(cx, 20.3)
text(cx + 2.0, 20.3, "$+\\,b_k$", size=6, ha="left")
arrow([(cx, 19.2), (cx, 15.2)])
text(cx, 13.9, "$z_k$", size=6.5)
text(cx, 11.0, "$A_k = \\sigma(z_k)$", size=6.3, color=AUD_EC)

box(SEP + 1.4, 1.2, W - SEP - 2.2, 7.4, "", fc="#fafafa", ec="#cfcfcf", lw=0.5, r=0.8)
text(SEP + 2.4, 4.9,
     "$z_k = \\langle h_k, w_k\\rangle / \\sqrt{512} + b_k$: a 512→1 linear map per class,\n"
     "applied only to $h_k$. Its weight $w_k = W q_k + u_k$ is built from\n"
     "the class text ($u_k$ starts at 0), so the 309 weights share $W$.",
     size=5.2, ha="left", color=INK)

out = Path("docs/figures/stage1_architecture")
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".png"), dpi=300)
print("wrote", out.with_suffix(".pdf"), out.with_suffix(".png"))
