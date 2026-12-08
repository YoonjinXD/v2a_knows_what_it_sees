"""Paper-style results table for the talk (Stage 1, val): first the structures, then techniques added to v3.

    .venv/bin/python scripts/figures/results_table.py   ->  docs/figures/results_table.{pdf,png,svg}

Top block, structure only: every model reads the plain v1 decoders (BCE, no mixup, no learned head; v1_base_r2*).
Bottom block, v3 with one technique added per row, cumulatively. Columns: off-screen Pooled AP, Macro AP,
Precision, Recall, F1 (eval/report.py: ap_scores, the same as scripts/method_b/evaluate.py), the mean over the listed
seeds, from each run's val_logits.npz. Δ is the Macro AP change against the row above. Rows whose runs do not
exist yet show a dash and fill in after a git pull.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from v2a_offscreen.eval.report import AnswerKey, run_ap_scores  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "stage1"
COLS = [("pooled_ap_off", "Pooled AP"), ("macro_ap_off", "Macro AP"), ("precision_off", "Precision"),
        ("recall_off", "Recall"), ("f1_off", "F1")]
BLOCKS = [  # (block title, [(label, detail, runs)])
    ("Structure (plain A / V decoders: BCE, no mixup)", [
        ("v1", "A + V decoders, product rule", ["v1_base_r2", "v1_base_r2_s1"]),
        ("v2", "v1 + sync decoder (1 seed)", ["v2_fusion"]),
        ("v3", "off-screen decoder over the A / V answers", ["v3_plain", "v3_plain_s1"]),
    ]),
    ("Techniques added to v3 (one per row, cumulative)", [
        ("v3", "structure (as above)", ["v3_plain", "v3_plain_s1"]),
        ("", "+ mixup in the A / V decoders", ["v3_insample", "v3_insample_s1"]),
        ("", "+ cross-fit answers", ["v3", "v3_s1"]),
        ("", "+ mixup in v3", ["v3_mix", "v3_mix_s1"]),
    ]),
]

data_cfg = yaml.safe_load((ROOT / "configs/data/vggsound.yaml").read_text())
for k in ("labels_dir", "split_dir", "exclude"):
    data_cfg[k] = str(ROOT / data_cfg[k])
key = AnswerKey(data_cfg)
cache: dict[str, dict] = {}


def mean_scores(runs: list[str]) -> dict | None:
    got = []
    for r in runs:
        if (RES / r / "val_logits.npz").exists():
            got.append(cache.setdefault(r, run_ap_scores(RES / r, key)))
    return {k: sum(g[k] for g in got) / len(got) for k, _ in COLS} if got else None


values = [[mean_scores(runs) for _, _, runs in rows] for _, rows in BLOCKS]

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "none"})
ROW_H = 5.2
n_rows = sum(len(rows) for _, rows in BLOCKS)
W, H = 140.0, 22.0 + n_rows * ROW_H + len(BLOCKS) * 6.0
fig = plt.figure(figsize=(W / 20, H / 20))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
INK, MUTED, UP, DOWN = "#222222", "#8a8a8a", "#2e7d5a", "#b03a2e"
X_LABEL, X_DETAIL = 3.0, 12.0
X_COLS = [72.0, 85.0, 98.0, 110.0, 121.0]
X_DELTA = 132.0


def rule(y, lw):
    ax.plot([2.0, W - 2.0], [y, y], color=INK, lw=lw, solid_capstyle="butt")


y = H - 3.0
rule(y, 1.2)
y -= 3.6
ax.text(X_LABEL, y, "Method", size=9, weight="bold", va="center", color=INK)
for x, (_, name) in zip(X_COLS, COLS):
    ax.text(x, y, name, size=9, weight="bold", va="center", ha="center", color=INK)
ax.text(X_DELTA, y, "Δ", size=9, weight="bold", va="center", ha="center", color=INK)
y -= 3.4
rule(y, 0.6)
for b, ((title, rows), vals) in enumerate(zip(BLOCKS, values)):
    if b:
        rule(y, 0.6)
    y -= 3.4
    ax.text(X_LABEL, y, title, size=8.2, style="italic", va="center", color=MUTED)
    y -= 1.2
    have = [v for v in vals if v]
    best = {k: max(v[k] for v in have) for k, _ in COLS} if have else {}
    prev = None
    for (label, detail, _), v in zip(rows, vals):
        y -= ROW_H / 2 + 0.6
        col = MUTED if v is None else INK
        ax.text(X_LABEL, y, label, size=9, weight="bold", va="center", color=col)
        ax.text(X_DETAIL, y, detail, size=9, va="center", color=col)
        for x, (k, _) in zip(X_COLS, COLS):
            s = "–" if v is None else f"{v[k]:.3f}"
            top = v is not None and len(have) > 1 and abs(v[k] - best[k]) < 1e-9
            ax.text(x, y, s, size=9, va="center", ha="center", color=col, weight="bold" if top else "normal")
        if b == 1 and v is not None and prev is not None:
            d = v["macro_ap_off"] - prev["macro_ap_off"]
            ax.text(X_DELTA, y, f"{d:+.3f}", size=8.5, va="center", ha="center", color=UP if d > 0 else DOWN)
        prev = v
        y -= ROW_H / 2 - 0.6
y -= 1.0
rule(y, 1.2)
notes = [
    "Val split (765 clips), off-screen task, mean of 2 seeds (v2: 1). Pooled AP: all (clip, class) pairs at once; "
    "Macro AP: mean of per-class AP.",
    "Precision / Recall / F1 at one threshold t_O tuned on val. Δ: Macro AP change against the row above.",
    "Cross-fit: training clips answered by v1 models that never trained on them; val answers are the mean of those "
    "4 models.",
]
for i, n in enumerate(notes):
    ax.text(2.0, y - 3.2 - 3.0 * i, n, size=6.8, color=MUTED, va="center")

out = ROOT / "docs" / "figures" / "results_table"
for ext in ("pdf", "svg"):
    fig.savefig(out.with_suffix(f".{ext}"), bbox_inches="tight", pad_inches=0.05)
fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.05)
for (title, rows), vals in zip(BLOCKS, values):
    print(title)
    for (label, detail, _), v in zip(rows, vals):
        print(f"  {label:3s} {detail:44s}", "  ".join("   -  " if v is None else f"{v[k]:.3f}" for k, _ in COLS))
