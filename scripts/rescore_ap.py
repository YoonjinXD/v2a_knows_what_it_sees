"""Re-score every Stage 1 run on val with Pooled AP, Macro AP, Precision, Recall and F1 (laptop, seconds).

    python scripts/rescore_ap.py      # -> results/stage1/summary_ap.md, summary_ap.csv

For the off-screen task (score O, as everywhere: σ(z_A)(1 − σ(z_V)), with v2's S, or σ(z_off) for the learned
heads and v3):
  Pooled AP   AP over all (clip, class) pairs at once: frequent classes weigh more.
  Macro AP    AP per class, then the mean over classes with a positive (= mAP off of results/stage1/summary.md).
  Precision / Recall / F1   over all pairs at the one threshold t_O tuned on val for best F1 (as in eval.json).
A second table gives Pooled and Macro AP for A and V. Reads only the saved val logits; writes no run files.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score

from v2a_offscreen.eval.metrics import evaluate, offscreen_score, per_class_ap, truths
from v2a_offscreen.eval.report import AnswerKey, load_logits, load_off_logits, load_sync_logits, split_ids

ROOT = Path("results/stage1")


def kind(name: str) -> str:
    if name.startswith("v0"):
        return "v0"
    if name.startswith("v1_r5_fold"):
        return "v1 (cross-fit fold for v3)"
    return name.split("_")[0]


def scores(clips: list[str], z_a, z_v, z_s, z_off, key: AnswerKey) -> dict[str, float]:
    t = key.targets(clips)
    y = truths(t)
    o = offscreen_score(z_a, z_v, z_s, z_off)
    m = evaluate(z_a, z_v, t, z_s=z_s, z_off=z_off)
    out = {"pooled_ap_off": average_precision_score(y["off"].ravel(), o.ravel()),
           "macro_ap_off": float(np.nanmean(per_class_ap(y["off"], o))),
           "precision_off": m["precision_off"], "recall_off": m["recall_off"], "f1_off": m["f1_off"], "t_o": m["t_o"]}
    for h, z in (("a", z_a), ("v", z_v)):
        out[f"pooled_ap_{h}"] = average_precision_score(y[h].ravel(), np.ravel(z))
        out[f"macro_ap_{h}"] = float(np.nanmean(per_class_ap(y[h], z)))
    return out


def main() -> None:
    cfg = yaml.safe_load(Path("configs/data/vggsound.yaml").read_text())
    key = AnswerKey(cfg)
    val = set(split_ids(cfg, "val"))
    rows = {}
    for f in sorted(ROOT.glob("**/val_logits.npz")):
        d = f.parent
        clips, z_a, z_v = load_logits(f)
        if set(clips) != val:
            raise SystemExit(f"{d}: its logits are not the current val clips")
        rows[str(d.relative_to(ROOT))] = scores(clips, z_a, z_v, load_sync_logits(f), load_off_logits(f), key)
    # reference: calls nothing; a constant score's AP is the share of positives (pooled) or per class (macro)
    clips = sorted(val)
    y = truths(key.targets(clips))
    nothing = {"precision_off": 0.0, "recall_off": 0.0, "f1_off": 0.0, "t_o": np.inf}
    for h in ("off", "a", "v"):
        nothing[f"pooled_ap_{h}"] = float(y[h].mean())
        nothing[f"macro_ap_{h}"] = float(np.mean([y[h][:, c].mean() for c in range(y[h].shape[1]) if y[h][:, c].any()]))
    rows["(predict nothing)"] = nothing

    df = pd.DataFrame.from_dict(rows, orient="index")
    df.insert(0, "kind", [kind(n) if n != "(predict nothing)" else "reference" for n in df.index])
    df.index.name = "run"
    df.round(4).to_csv(ROOT / "summary_ap.csv")

    def table(cols: list[str], names: list[str]) -> list[str]:
        lines = ["| run | kind | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(cols)]
        for run, r in df.iterrows():
            lines.append(f"| {run} | {r['kind']} | " + " | ".join(f"{r[c]:.3f}" for c in cols) + " |")
        return lines

    md = [
        "# Stage 1 runs on val: Pooled AP, Macro AP, Precision, Recall, F1",
        "",
        "`scripts/rescore_ap.py`, from each run's saved val logits (765 clips × 309 classes). Off-screen score O as in "
        "`summary.md` (product rule, with S for v2, σ(z_off) for runs with the learned head and for v3). **Pooled AP**: "
        "AP over all (clip, class) pairs together, so frequent classes weigh more. **Macro AP**: AP per class, mean over "
        "classes with a positive (= mAP off of `summary.md`). **Precision / Recall / F1**: over all pairs at the one "
        "threshold t_O tuned on val for best F1. The last row predicts nothing (its AP is the share of positives).",
        "",
        "## Off-screen",
        "",
        *table(["pooled_ap_off", "macro_ap_off", "precision_off", "recall_off", "f1_off"],
               ["Pooled AP", "Macro AP", "Precision", "Recall", "F1"]),
        "",
        "## Audible and visible (threshold-free)",
        "",
        "v2 and v3 runs carry the A and V of the v1 runs they build on (v3: the mean of the 4 cross-fit folds).",
        "",
        *table(["pooled_ap_a", "macro_ap_a", "pooled_ap_v", "macro_ap_v"],
               ["Pooled AP A", "Macro AP A", "Pooled AP V", "Macro AP V"]),
        "",
    ]
    (ROOT / "summary_ap.md").write_text("\n".join(md))
    print(df[["kind", "pooled_ap_off", "macro_ap_off", "precision_off", "recall_off", "f1_off"]].round(3).to_string())
    print(f"wrote {ROOT / 'summary_ap.md'} and {ROOT / 'summary_ap.csv'}")


if __name__ == "__main__":
    main()
