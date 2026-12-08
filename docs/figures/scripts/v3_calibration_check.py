"""v3 pre-check: do the frozen v1 decoders fit their own training clips more tightly than val?

    .venv/bin/python docs/figures/scripts/v3_calibration_check.py
    ->  docs/figures/v3_calibration_check.{pdf,png}, evaluation/results/v3_check/bce_gap.md

Reads only what step 6 already pushed: run.json's train_eval (BCE of the best epoch on all training clips, no
augmentation) and metrics.jsonl (val BCE of the same epoch). If train BCE is clearly lower, a v3 trained on
in-sample A / V outputs would learn to trust them more than it should on val (stacking leakage).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RUNS = {"v1_r5_off_mixup": "seed 0", "v1_r5_off_mixup_s1": "seed 1"}
HEADS = [("A", "val_loss_a", "#2f6db5"), ("V", "val_loss_v", "#c96f1c"), ("off", "val_loss_off", "#7d3fa0")]

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42})
rows = []
for run, label in RUNS.items():
    d = ROOT / "evaluation" / "results" / run
    info = json.loads((d / "run.json").read_text())
    best = info["best_epoch"]
    m = next(h for h in map(json.loads, (d / "metrics.jsonl").read_text().splitlines()) if h["epoch"] == best)
    for head, val_key, _ in HEADS:
        rows.append((run, label, best, head, info["train_eval"][head]["bce"], m[val_key]))

fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.0), sharey=False)
for ax, (head, _, color) in zip(axes, HEADS):
    sub = [r for r in rows if r[3] == head]
    x = np.arange(len(sub))
    tr = [r[4] for r in sub]
    va = [r[5] for r in sub]
    ax.bar(x - 0.18, tr, 0.34, color=color, alpha=0.45, label="train clips (in-sample)")
    ax.bar(x + 0.18, va, 0.34, color=color, label="val clips")
    for i, (a, b) in enumerate(zip(tr, va)):
        ax.text(i + 0.18, b, f"×{b / a:.2f}", ha="center", va="bottom", size=6.5)
    ax.set_xticks(x, [r[1] for r in sub])
    ax.set_title({"A": "A (audible)", "V": "V (visible)", "off": "off-screen"}[head], size=7.5)
    ax.set_ylim(0, max(va) * 1.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("BCE per class pair, best epoch")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=6.5, loc="lower center", ncol=2,
           bbox_to_anchor=(0.5, 0.98))
fig.suptitle("v1_r5_off_mixup fits its training clips more tightly than val  (×: val / train)", size=7.5,
             x=0.5, y=1.12)
fig.tight_layout()
out = ROOT / "docs" / "figures" / "v3_calibration_check"
fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")

md = ["# v3 pre-check: train vs val BCE of the frozen v1 decoders", "",
      "From `run.json` (`train_eval`: best epoch on all training clips, no augmentation) and `metrics.jsonl` "
      "(val BCE, same epoch).", "",
      "| run | best epoch | head | train BCE | val BCE | val / train |", "|---|---|---|---|---|---|"]
md += [f"| {r[0]} | {r[2]} | {r[3]} | {r[4]:.4f} | {r[5]:.4f} | {r[5] / r[4]:.2f} |" for r in rows]
(ROOT / "evaluation" / "results" / "v3_check" / "bce_gap.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
