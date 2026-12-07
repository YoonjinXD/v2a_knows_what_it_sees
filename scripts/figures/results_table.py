"""Paper-style results table for the talk (Stage 1, val).

    .venv/bin/python scripts/figures/results_table.py   ->  docs/figures/results_table.{pdf,png,svg}

Every number is read from results/stage1/<run>/eval.json (written by scripts/evaluate.py) and averaged over the
two seeds of each setting. "Predict nothing" (chance) comes from summary.md's reference row.
Rows whose runs do not exist yet (v3) show a dash.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "stage1"
COLS = [("map_a", "mAP$_A$"), ("map_v", "mAP$_V$"), ("map_off", "mAP$_{off}$"), ("f1_off", "F1$_{off}$")]
ROWS = [  # (label, detail, runs)
    ("Chance", "predict nothing", None),
    ("v0", "PE-AV zero-shot", ["v0/pe-av-large"]),
    ("v1", "A + V decoders, product rule", ["v1_base_r2", "v1_base_r2_s1"]),
    ("v1", "+ learned off-screen head + mixup", ["v1_r5_off_mixup", "v1_r5_off_mixup_s1"]),
    ("v3", "off-screen decoder over A / V answers", ["v3", "v3_s1"]),
]


def load(run: str) -> dict | None:
    f = RES / run / "eval.json"
    return json.loads(f.read_text()) if f.exists() else None


def chance() -> dict:
    """The "(predict nothing)" row of results/stage1/summary.md (scripts/evaluate.py): per-class AP of a constant
    score is the class's share of positives, averaged over classes, so it is not the pooled share."""
    row = next(line for line in (RES / "summary.md").read_text().splitlines()
               if line.startswith("| (predict nothing) |"))
    map_a, map_v, map_off = (float(x) for x in row.strip("|").split("|")[1:4])
    return {"map_a": map_a, "map_v": map_v, "map_off": map_off, "f1_off": 0.0}


values = []
for _, _, runs in ROWS:
    if runs is None:
        values.append(chance())
        continue
    evs = [e for e in map(load, runs) if e is not None]
    values.append({k: sum(e[k] for e in evs) / len(evs) for k, _ in COLS} if evs else None)
best = {k: max(v[k] for v in values[1:] if v) for k, _ in COLS}

plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "pdf.fonttype": 42,
                     "svg.fonttype": "none"})
W, H = 128.0, 50.0                       # canvas units; 20 units = 1 inch
fig = plt.figure(figsize=(W / 20, H / 20))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
INK, MUTED = "#222222", "#8a8a8a"
X_LABEL, X_DETAIL = 3.0, 15.0
X_COLS = [76.0, 89.0, 102.0, 117.0]
ROW_H = 5.2
y = H - 4.0


def rule(y, lw):
    ax.plot([2.0, W - 2.0], [y, y], color=INK, lw=lw, solid_capstyle="butt")


rule(y, 1.2)
y -= 3.6
ax.text(X_LABEL, y, "Method", size=9, weight="bold", va="center", color=INK)
for x, (_, name) in zip(X_COLS, COLS):
    ax.text(x, y, name, size=9, weight="bold", va="center", ha="center", color=INK)
y -= 3.4
rule(y, 0.6)
y -= ROW_H / 2 + 0.4
for i, ((label, detail, _), v) in enumerate(zip(ROWS, values)):
    missing = v is None
    col = MUTED if (missing or i == 0) else INK
    ax.text(X_LABEL, y, label, size=9, weight="bold" if i else "normal", va="center", color=col)
    ax.text(X_DETAIL, y, detail, size=9, va="center", color=col)
    for x, (k, _) in zip(X_COLS, COLS):
        s = "–" if missing else f"{v[k]:.3f}"
        top = not missing and i > 0 and abs(v[k] - best[k]) < 1e-9
        ax.text(x, y, s, size=9, va="center", ha="center", color=col, weight="bold" if top else "normal")
    if i == 0:                                   # separate the chance row from the models
        rule(y - ROW_H / 2, 0.35)
    y -= ROW_H
y += ROW_H / 2 - 0.4
rule(y, 1.2)
ax.text(2.0, y - 3.4, "Val split (765 clips), mean of 2 seeds. mAP needs no threshold; F1$_{off}$ uses one threshold "
        "$t_O$ tuned on val.", size=7.2, color=MUTED, va="center")
ax.text(2.0, y - 6.6, "v3 reads the mean answers of 4 cross-fit v1 models, hence its higher mAP$_A$ / mAP$_V$; the "
        "product rule on those answers gives mAP$_{off}$ 0.432.", size=7.2, color=MUTED, va="center")
ax.text(2.0, y - 9.8, "Oracle (v1): with true A labels, F1$_{off}$ rises to 0.738; with true V labels, only to 0.483.",
        size=7.2, color=MUTED, va="center")

out = ROOT / "docs" / "figures" / "results_table"
for ext in ("pdf", "svg"):
    fig.savefig(out.with_suffix(f".{ext}"), bbox_inches="tight", pad_inches=0.05)
fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.05)
for (label, detail, _), v in zip(ROWS, values):
    print(f"{label:16s} {detail:40s}", "  ".join("   -  " if v is None else f"{v[k]:.3f}" for k, _ in COLS))
