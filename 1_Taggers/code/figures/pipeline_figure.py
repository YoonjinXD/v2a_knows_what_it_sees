"""Figure: the training-free off-screen pipeline (Modules 1a, 1b, 2 -> LLM judge), two judge pipelines.

    python code/figures/pipeline_figure.py      ->  figures/pipeline.{png,pdf}

Same drawing style as v2a_knows_what_it_sees/scripts/figures/stage1_architecture.py. Every setting in the
figure is read off the code: audio_tagger.py (models, 0.05 s grid, merge 0.15 s, min 0.2 s), the rule in
outputs/dev/threshold_choice.json, audio_captioner.py, video_tagger.py and llm_judge.py (judge inputs per
variant, verdicts, prompt v2 cross-check rule).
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

INK, MUTED = "#222222", "#6b6b6b"
FROZEN_FC, FROZEN_EC = "#efefef", "#9a9a9a"
AUD_FC, AUD_EC = "#dde8f6", "#2f6db5"      # audio taggers (PANNs, BEATs) and their events
CAP_FC, CAP_EC = "#e2f1e4", "#3e8d4f"      # audio captioner (AF3)
VID_FC, VID_EC = "#fbe5cf", "#c96f1c"      # video tagger (Qwen)
JDG_FC, JDG_EC = "#efe3f6", "#7d3fa0"      # LLM judge

W, H = 150.0, 84.0           # canvas units; 20 units = 1 inch
fig = plt.figure(figsize=(W / 20, H / 20))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")


def box(x, y, w, h, text="", fc="white", ec=INK, lw=0.7, ls="-", r=0.8, size=6.0, color=INK, z=2, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", size=size, color=color, zorder=z + 1,
                linespacing=1.3, **kw)


def arrow(pts, color=INK, lw=0.8, ls="-"):
    pts = list(pts)
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=1, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=5, color=color, lw=lw,
                                 ls=ls, zorder=1, shrinkA=0, shrinkB=0))


def text(x, y, s, size=6.0, color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, size=size, color=color, ha=ha, va=va, linespacing=1.3, zorder=5, **kw)


def strip(x, y, n, cw, ch, fc, ec):
    fade = np.r_[np.ones(n - 2), [0.55, 0.3]]
    for i in range(n):
        ax.add_patch(Rectangle((x + i * cw, y), cw, ch, fc=fc, ec=ec, lw=0.4, alpha=fade[i], zorder=3))


# rows ---------------------------------------------------------------------------------------------------
yP, yB, yC, yQ = 69.0, 57.0, 41.0, 23.0          # PANNs, BEATs, AF3, Qwen
yA_in, yV_in = (yP + yC) / 2, yQ                  # audio and video inputs
M_X0, M_X1 = 24.0, 57.0                           # frozen model boxes
E_X0, E_X1 = 61.0, 78.0                           # ensemble box
J_X0, J_X1 = 99.5, 121.0                          # judge boxes
yJA, yJB = 63.0, 35.0                             # judge A, judge B
O_X0, O_X1 = 125.0, 149.0                         # output box

text(1.0, 81.5, "Training-free off-screen sound detection: three frozen perception modules and an LLM judge",
     size=7.5, ha="left", weight="bold")

# inputs -------------------------------------------------------------------------------------------------
t = np.linspace(0, 1, 400)
env = 0.35 + 0.65 * np.abs(np.sin(2.6 * np.pi * t)) * (0.6 + 0.4 * np.sin(9 * np.pi * t) ** 2)
wave = env * np.sin(2 * np.pi * 34 * t) * np.cos(2 * np.pi * 3 * t + 0.4)
ax.plot(1.5 + 7.8 * t, yA_in + 2.4 * wave, color=AUD_EC, lw=0.4, zorder=3)
text(10.6, yA_in, "Audio, 10 s\naudio.wav\n16 kHz mono", ha="left", size=5.6)
for i, off in enumerate([1.6, 0.8, 0.0]):
    ax.add_patch(Rectangle((1.6 + off, yV_in - 2.8 + off), 5.8, 4.2, fc=["#d9d4c7", "#e6e1d3", "#f3eee0"][i],
                           ec=MUTED, lw=0.5, zorder=3 + i))
ax.add_patch(plt.Polygon([[1.7, yV_in - 2.7], [4.2, yV_in - 0.1], [5.7, yV_in - 1.3], [7.3, yV_in - 2.7]],
                         fc="#a7b79a", ec="none", zorder=6))
ax.add_patch(plt.Circle((6.2, yV_in + 0.5), 0.55, fc="#e7b04b", ec="none", zorder=6))
text(10.6, yV_in, "Video, 10 s\nvideo.mp4", ha="left", size=5.6)

# frozen perception modules ------------------------------------------------------------------------------
box(M_X0 - 1.5, 15.0, M_X1 - M_X0 + 3.0, 62.0, "", fc="#f7f7f7", ec=FROZEN_EC, lw=0.6, ls=(0, (3, 2)), r=1.2,
    z=0)
text((M_X0 + M_X1) / 2, 75.3, "Frozen perception modules (no training)", size=6.2, weight="bold", color=MUTED)
mods = [
    (yP, AUD_FC, AUD_EC, "Module 1a, audio tagger 1: PANNs",
     "Cnn14_DecisionLevelMax, 32 kHz\nframe-wise, 527 AudioSet classes"),
    (yB, AUD_FC, AUD_EC, "Module 1a, audio tagger 2: BEATs",
     "iter3+ AS2M cpt2, 16 kHz\n1 s window, 0.25 s hop, 527 classes"),
    (yC, CAP_FC, CAP_EC, "Module 1b, audio captioner: AF3",
     "Audio Flamingo 3, 4-bit: free caption +\nspeech? voice-over? music? background score?"),
    (yQ, VID_FC, VID_EC, "Module 2, video tagger: Qwen2.5-VL",
     "7B, 4-bit, 2 fps; only what is visible: sources,\npeople talking / singing, instruments, static image"),
]
for y, fc, ec, title, body in mods:
    box(M_X0, y - 5.0, M_X1 - M_X0, 10.0, "", fc=fc, ec=ec)
    text((M_X0 + M_X1) / 2, y + 2.4, title, size=5.8, weight="bold")
    text((M_X0 + M_X1) / 2, y - 1.6, body, size=5.1, color="#333333")

# input arrows
ax.plot([19.5, 21.5], [yA_in, yA_in], color=INK, lw=0.8, zorder=1)
for y in (yP, yB, yC):
    arrow([(21.5, yA_in), (21.5, y), (M_X0, y)])
arrow([(18.5, yV_in), (M_X0, yV_in)])

# ensemble -> audio events ------------------------------------------------------------------------------
box(E_X0, yB - 5.0, E_X1 - E_X0, yP - yB + 10.0, "", fc="white", ec=AUD_EC)
text((E_X0 + E_X1) / 2, (yP + yB) / 2 + 6.4, "Ensemble", size=6.0, weight="bold", color=AUD_EC)
text((E_X0 + E_X1) / 2, (yP + yB) / 2 - 0.2,
     "0.05 s grid\nactive if\nPANNs ≥ 0.1\nor BEATs ≥ 0.5\n(chosen on dev)\nmerge < 0.15 s,\ndrop < 0.2 s",
     size=5.1, color="#333333")
arrow([(M_X1, yP), (E_X0, yP)], color=AUD_EC)
arrow([(M_X1, yB), (E_X0, yB)], color=AUD_EC)

# feature strips between modules and judges
SX, NC, CW = 81.5, 5, 1.2
mid = SX + NC * CW / 2
for y, fc, ec, name, note in [
    ((yP + yB) / 2, AUD_FC, AUD_EC, "audio events", "label, start, end,\nconf per model"),
    (yC, CAP_FC, CAP_EC, "caption", "text + yes/no,\nno timing"),
    (yQ, VID_FC, VID_EC, "video tags", "visible sources,\npeople, instruments"),
]:
    strip(SX, y - 0.9, NC, CW, 1.8, fc, ec)
    text(mid, y + 3.0, name, size=5.2, color=ec)
    text(mid, y - 3.6, note, size=4.6, color=MUTED)
arrow([(E_X1, (yP + yB) / 2), (SX - 0.2, (yP + yB) / 2)], color=AUD_EC)
arrow([(M_X1, yC), (SX - 0.2, yC)], color=CAP_EC)
arrow([(M_X1, yQ), (SX - 0.2, yQ)], color=VID_EC)

# routing to the two judges: audio events -> A and B, caption -> B only, video tags -> A and B
SE = SX + NC * CW + 0.2                                   # right end of the strips
bus_a, bus_v = 95.0, 97.0
ax.plot([SE, bus_a], [(yP + yB) / 2] * 2, color=AUD_EC, lw=0.8, zorder=1)
arrow([(bus_a, (yP + yB) / 2), (bus_a, yJA + 2.0), (J_X0, yJA + 2.0)], color=AUD_EC)
arrow([(bus_a, (yP + yB) / 2), (bus_a, yJB + 3.0), (J_X0, yJB + 3.0)], color=AUD_EC)
arrow([(SE, yC), (93.0, yC), (93.0, yJB), (J_X0, yJB)], color=CAP_EC)
ax.plot([SE, bus_v], [yQ, yQ], color=VID_EC, lw=0.8, zorder=1)
arrow([(bus_v, yQ), (bus_v, yJA - 2.0), (J_X0, yJA - 2.0)], color=VID_EC)
arrow([(bus_v, yQ), (bus_v, yJB - 3.0), (J_X0, yJB - 3.0)], color=VID_EC)

# judges -------------------------------------------------------------------------------------------------
for y, tag, name, sees, extra in [
    (yJA, "A", "tagger_video", "sees: audio events + video tags", "every sound must come\nfrom the audio events"),
    (yJB, "B", "tagger_caption_video", "sees: audio events + caption\n+ video tags",
     "cross-check: a sound only the\ncaption names → uncertain\n(except speech and music)"),
]:
    h = 15.0 if tag == "A" else 19.0
    box(J_X0, y - h / 2, J_X1 - J_X0, h, "", fc=JDG_FC, ec=JDG_EC)
    text((J_X0 + J_X1) / 2, y + h / 2 - 2.2, f"LLM judge, pipeline {tag}", size=5.9, weight="bold")
    text((J_X0 + J_X1) / 2, y + h / 2 - 4.6, name, size=5.4, color=JDG_EC, family="monospace")
    text((J_X0 + J_X1) / 2, y + h / 2 - 7.0 - (1.2 if tag == "B" else 0), sees, size=5.0)
    text((J_X0 + J_X1) / 2, y - h / 2 + 3.2 + (0.6 if tag == "B" else 0), extra, size=4.7, color=MUTED)
text((J_X0 + J_X1) / 2, (yJA + yJB) / 2 + 1.2, "Claude Haiku 5.5\neffort medium, JSON schema", size=5.0,
     color=JDG_EC)

# output -------------------------------------------------------------------------------------------------
oy0, oy1 = 25.0, 73.0
box(O_X0, oy0, O_X1 - O_X0, oy1 - oy0, "", fc="white", ec=JDG_EC, lw=0.9)
oc = (O_X0 + O_X1) / 2
text(oc, oy1 - 2.8, "Per clip: list of sounds", size=6.0, weight="bold")
text(oc, oy1 - 5.6, "verdict, remove, sam_prompt, spans", size=4.8, color=MUTED)
rows = [("background music", "off_screen", "remove", JDG_EC),
        ("man speaking", "on_screen", "keep", INK),
        ("dog barking", "false_detection", "keep", MUTED),
        ("bell ringing", "uncertain", "keep", MUTED)]
for i, (snd, verdict, act, col) in enumerate(rows):
    y = oy1 - 11.5 - i * 7.6
    weight = "bold" if act == "remove" else "normal"
    text(O_X0 + 1.4, y + 1.4, f"“{snd}”", size=5.2, ha="left", color=col, weight=weight, style="italic")
    text(O_X0 + 1.4, y - 1.6, verdict, size=4.9, ha="left", color=MUTED, family="monospace")
    text(O_X1 - 1.4, y - 1.6, act, size=5.0, ha="right", color=col, weight=weight)
    ax.plot([O_X0 + 1.2, O_X1 - 1.2], [y - 3.7, y - 3.7], color="#e3e3e3", lw=0.4, zorder=2)
text(oc, oy0 + 3.0, "remove = true only\nfor off_screen", size=4.8, color=MUTED)
arrow([(J_X1, yJA), (123.0, yJA), (123.0, (oy0 + oy1) / 2 + 3), (O_X0, (oy0 + oy1) / 2 + 3)], color=JDG_EC)
arrow([(J_X1, yJB), (123.0, yJB), (123.0, (oy0 + oy1) / 2 - 3), (O_X0, (oy0 + oy1) / 2 - 3)], color=JDG_EC)

# Module 4 (planned)
box(O_X0, 14.0, O_X1 - O_X0, 7.5, "Module 4: SAM Audio\nseparate and subtract\n(planned, not built)", fc="white",
    ec=FROZEN_EC, ls=(0, (2, 1.5)), size=5.0, color=MUTED)
arrow([(oc, oy0), (oc, 21.5)], color=FROZEN_EC, ls=(0, (2, 1.5)))

# which source feeds which pipeline ----------------------------------------------------------------------
ax.plot([1, W - 1], [11.0, 11.0], color="#d0d0d0", lw=0.5)
text(1.0, 8.2, "Judge inputs by pipeline:", size=6.0, ha="left", weight="bold")
cols = [("audio events (PANNs + BEATs)", AUD_EC, AUD_FC), ("caption (AF3)", CAP_EC, CAP_FC),
        ("video tags (Qwen2.5-VL)", VID_EC, VID_FC)]
cx = [48.0, 78.0, 108.0]
for (name, ec, fc), x in zip(cols, cx):
    box(x - 13.0, 6.6, 26.0, 3.2, name, fc=fc, ec=ec, r=0.4, size=5.2)
for row, (label, marks) in enumerate([("A  tagger_video", ["✓", "–", "✓"]),
                                      ("B  tagger_caption_video", ["✓", "✓", "✓"])]):
    y = 4.4 - row * 2.8
    text(3.0, y, label, size=5.4, ha="left", family="monospace", color=JDG_EC)
    for m, x in zip(marks, cx):
        text(x, y, m, size=6.4, color=INK if m == "✓" else MUTED, family="DejaVu Sans")   # Arial has no ✓

out = Path(__file__).resolve().parents[2] / "figures"
out.mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(out / f"pipeline.{ext}", dpi=300)
print("wrote", out / "pipeline.png", "and", out / "pipeline.pdf")
